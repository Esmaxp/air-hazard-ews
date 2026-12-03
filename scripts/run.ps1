<#
 airews demo process manager (Windows). Mirrors sense-main's scripts/run.sh.

   scripts/run.ps1 start     start the demo server, logs under logs/
   scripts/run.ps1 stop      stop it
   scripts/run.ps1 status    show whether it is up + the last log lines
   scripts/run.ps1 logs      print the captured log

 Env: AIREWS_PORT (default 8000), AIREWS_HOST (default 127.0.0.1).
 Logs rotate per run: logs/demo.log is the live file, the previous run is kept as
 logs/demo-<timestamp>.log.
 The fixed-camera detector needs CUDA torch, which lives in the separate .venv-gpu
 (torch 2.7.1+cu118, see ADR-010). Override with AIREWS_PYTHON; if .venv-gpu is missing the
 script falls back to `uv run` (CPU torch, much slower detector).
#>
param([Parameter(Position = 0)][ValidateSet('start', 'stop', 'status', 'logs')][string]$Cmd = 'status')

$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
$LogDir = Join-Path $Root 'logs'
$Log = Join-Path $LogDir 'demo.log'
$PidFile = Join-Path $LogDir 'demo.pid'
$Port = if ($env:AIREWS_PORT) { $env:AIREWS_PORT } else { '8000' }
$BindHost = if ($env:AIREWS_HOST) { $env:AIREWS_HOST } else { '127.0.0.1' }

function Get-DemoPid {
    if (-not (Test-Path $PidFile)) { return $null }
    $id = [int](Get-Content $PidFile)
    if (Get-Process -Id $id -ErrorAction SilentlyContinue) { return $id }
    Remove-Item $PidFile -ErrorAction SilentlyContinue
    return $null
}

switch ($Cmd) {
    'start' {
        if (Get-DemoPid) { Write-Output "already running (pid $(Get-DemoPid)) on http://${BindHost}:${Port}"; break }
        New-Item -ItemType Directory -Force $LogDir | Out-Null
        if (Test-Path $Log) { Move-Item $Log (Join-Path $LogDir ("demo-{0:yyyyMMdd-HHmmss}.log" -f (Get-Date))) }
        $gpuPy = Join-Path $Root '.venv-gpu\Scripts\python.exe'
        $py = if ($env:AIREWS_PYTHON) { $env:AIREWS_PYTHON } elseif (Test-Path $gpuPy) { $gpuPy } else { $null }
        $uvArgs = @('-m', 'uvicorn', 'airews.stream.app:app', '--host', $BindHost, '--port', $Port)
        if ($py) {
            # the venv does not install the project itself: put src and the repo root on the path
            $env:PYTHONPATH = "$Root\src;$Root"
            $exe = $py; $argList = $uvArgs
        } else {
            Write-Warning 'no .venv-gpu: falling back to uv run (CPU torch)'
            $exe = 'uv'; $argList = @('run', '--extra', 'video-classifier', 'python') + $uvArgs
        }
        $p = Start-Process -FilePath $exe -WorkingDirectory $Root -PassThru -WindowStyle Hidden `
            -RedirectStandardOutput $Log -RedirectStandardError (Join-Path $LogDir 'demo.err.log') `
            -ArgumentList $argList
        $p.Id | Set-Content $PidFile
        Write-Output "started (pid $($p.Id)) -> http://${BindHost}:${Port}  logs: $Log"
    }
    'stop' {
        $id = Get-DemoPid
        if (-not $id) { Write-Output 'not running'; break }
        # `uv` spawns the real server as a child: kill the whole tree, not just the launcher.
        & taskkill /PID $id /T /F | Out-Null
        Remove-Item $PidFile -ErrorAction SilentlyContinue
        Write-Output "stopped (pid $id)"
    }
    'status' {
        $id = Get-DemoPid
        if ($id) { Write-Output "running (pid $id) on http://${BindHost}:${Port}" } else { Write-Output 'not running' }
        if (Test-Path $Log) { Get-Content $Log -Tail 5 }
    }
    'logs' { if (Test-Path $Log) { Get-Content $Log } else { Write-Output 'no log yet' } }
}

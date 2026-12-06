# ADR-010: Fixed-camera detector path becomes the demo default; the motion-first path is retired from the UI

| | |
|---|---|
| Status | Accepted (owner decision, 2026-12-03) |
| Scope | Which chain `make demo` serves by default |
| Amends | ADR-003/ADR-005/ADR-007 (video front end) for the demo only; the code stays |

## Decision
1. The demo's default page (`/`) uses `/ws/fixed`: a whole-frame fine-tuned detector
   (`airews.detect`, experiment E-detector-v1), a box-merge step, a tracker, a 15-frame
   confidence-weighted class vote ("bilinmeyen" below 0.5), a user-drawn protected zone and
   BILGI / UYARI / ALARM events (`airews.detect.warning`, `airews.stream.fixed_session`).
2. The motion-first `FusedSession` (ego-motion, MOG2, visual classifier, simulated radar) is
   **off the default path**. ~~Its page is `/legacy.html`, `/ws/video` still exists, no code was deleted.~~ **Removed 2026-12-03, see the amendment at the end.**
3. The simulated radar is **not connected** on the new path. It raises no alarm and is not shown.

## Why (evidence)
- Owner's observation: on moving cameras every moving thing is classified; the user wants correct
  results from fixed-camera footage. Measured: the gate against clutter cost 81% of drones
  (ADR-009); the fine-tuned detector reaches test macro-F1 0.825 [0.745, 0.888] on Halmstad
  (`experiments/E-detector-v1/final_test.json`).
- Validation, zone = whole frame, 45 videos: 17/17 drone videos alarm (first alarm at the 1.0 s
  minimum), 0 alarms in 4.8 min of non-drone video (`warning_val.json`).

## Limits stated, not hidden
- Halmstad cameras are pan/tilt tracking cameras, not static ones; the chain is only claimed for
  the footage it was measured on. No empty-sky or clutter-only footage exists in the validation set,
  so false alarms per minute is a lower bound.
- Alarm rule, 1 s dwell, 0.5 unknown threshold and 15-frame window are [A] defaults validated on
  validation videos only. Test was run once for the detector, never for the warning chain.
- Bird recall is 0.61 on test: a bird can be missed or called unknown.

## Reverse if
A fixed-camera benign set (empty sky, clouds, birds, insects) shows false alarms per minute that
the owner will not accept; then the dwell, unknown threshold and detector threshold are re-chosen on
that set's validation part, or the motion-first path returns.

## Amendment, 2026-12-03: the old motion-first interface is removed; a radar simulation tab is added
Owner decision. **Removed** (still in git history; local tag `pre-ui-cleanup` = `ac956c5`):
`apps/web/legacy.html`, `apps/web/app.js`, `src/airews/stream/session.py` (`FusedSession`), the
`/ws/video` endpoint, `tests/unit/test_stream_session.py` and the old plan-view node test. Kept:
`stream/chain1_video.py` (used by `eval/video_pipeline_check.py`), `stream/chain2_radar.py`, the
upload/list/preview endpoints.

**Lost with it, stated:** the motion-first video stages (grey, foreground, Otsu, open/close,
labels), the Advisory/Caution/Warning tiers with time-to-event and the 10/30/60 s forecast dots,
the `[A]` assumptions panel, the MP4 backup recorder (**SC6 now has no UI path**), and the "menzil
bilinmiyor" caption (ADR-008 Section 6 still holds in the removed code's absence: nothing on the
fixed-camera path turns an unreliable class into a range).

**Added:** a "Radar Simulation" tab (`apps/web/radar.js`, `/ws/radar`). Range rings (200 m) and
azimuth lines (10 deg), numbered targets, a target list (No, class, range, azimuth, speed). Data
comes through one adapter, `stream/radar_source.py: RadarTargetSource`; today's implementation is
`eval/radar_scenario_source.py` (scenario file `configs/radar/sim_scenario_demo.json`, five targets
of five classes). **The class is stated by the scenario (`class_source="scenario"`), never perceived**;
the tab is labelled SIMULATION and carries `alarms_enabled: false`. A real radar later replaces only
`make_radar_source()` in `stream/app.py`. The "Developer" section renders the same scenario through
the simulated radar frame and the CFAR + morphology + CCL chain and says which targets the chain
found, so the course's image-processing chain stays visible (CLAUDE.md "never drop").

## Amendment, 2026-12-05: the default detector is E-detector-v3 (Halmstad + AOD-4 at 960 px)
Decision 1 above named `E-detector-v1`. The default weights are now `models/detector_v3.pth`
(`src/airews/detect/runtime.py: DEFAULT_WEIGHTS`). v1 and v2 stay on disk; rolling back is one line.

**Why.** v1 is Halmstad-only and does not transfer: on the AOD-4 test split it scores macro-F1
**0.102**, and on the owner's own unlabelled clips it calls a flock of birds and a stork `airplane`
and white quadcopters `helicopter`. v3 trains on Halmstad plus AOD-4 (every 2nd image per group) at a
960 px input: Halmstad validation 0.785 -> **0.791**, AOD-4 validation 0.542 -> **0.749** (drone
recall 0.16 -> 0.67), AOD-4 test 0.643 -> **0.668**. The pre-registered price is the clean Halmstad
test number, **0.825 -> 0.792** (-0.033, inside the pre-registered ~0.07 bound), and 0.056 s/frame
against 0.028. Pre-registration and full table: `experiments/E-detector-v3/`.

**Still broken, stated:** the clip that started this work (`4446375`, a close-range quadcopter against
overcast sky) is still named `airplane`/`helicopter` by v3, although the box is on the drone. No
labelled close-range quadcopter footage exists in either training set; this is a data gap, not a
threshold. The 42-clip table is unlabelled, so it reports behaviour, never accuracy, and the rise in
alarms (v1 0, v2 3, v3 12) was checked by eye to be real drones, not measured as a rate.

## Amendment, 2026-12-05: the radar tab becomes a live 360 deg PPI, raises alarms, and replays
Owner decisions, 2026-12-05. Three things change in the Radar Simulation tab, and one does not.

**(a) Full 360 deg, radar in the middle.** The tab drew a +-30 deg fan with the radar at the
bottom of the canvas, because it used `DEMO_RADAR_CONFIG` (the video-derived grid). It now uses the
grid E1 measured on: `RadarRenderConfig(range_max_m=1000)`, azimuth -pi..+pi, 200 range x 360
azimuth cells, one complete frame every 0.5 s. `apps/web/radar.js: planGeometry` grew a
full-circle arm (azimuth span >= 350 deg -> radar at the canvas centre); the fan arm is kept for
narrow-FOV sources. Why the default config and not the demo one: the demo calibration puts 20 dB
at 500 m and loses a drone-RCS target beyond ~450 m, while the default puts it at 1000 m and holds
the target to 800 m - both measured, `docs/SCOPE-FENCE.md`.

A rotating sweep line is drawn in the browser. It is cosmetic, and the caption under the canvas
says so in the UI, not only here: data arrives as one whole frame every 0.5 s, and blips never
advance between frames.

**(b) Targets come from the chain, not from a list.** `eval/radar_live_source.py:
LiveRadarSource` replaces `ScenarioRadarSource` as the default. It runs E1's call order once per
scan - `generate_scenario` -> `render_radar_frame` -> CA-CFAR + morphology + CCL -> GNN+EKF
tracker -> CV forecast -> `RiskEngine` - and takes the target list from the TRACKER's output
(range `hypot(east, north)` of the state mean, azimuth `atan2(east, north)`). Truth never reaches
the wire; the developer section still shows it, as before. The old scripted source and
`configs/radar/sim_scenario_demo.json` are **kept** as `source="scenario"`: the presentation
fallback and the rollback path, one word in the start message.

The scene also stops repeating. The old source ping-ponged five targets between two waypoints
forever (`_Path.state`'s `% (2*length)`); the live source starts a new `generate_scenario(i)` every
60 s, and the generator draws a fresh bearing, start range, family and target count each time.
Determinism is kept: `(set_id, seed, scene_index)` reproduces a scene exactly (SC1), and
`tests/unit/test_radar_live_source.py` compares two independent sources scan by scan.

**(c) The tab raises alarms, at a threshold that was measured.** `snapshot_to_wire` used to send
`alarms_enabled: false` unconditionally and `stream/radar_source.py` said "this module has no
alarm concept on purpose". Both are now wrong and both changed. The protected volume moved to the
radar itself (0, 0), the E1 curve was re-measured in that geometry as `E1-radar-centre`, and ONE
operating point was frozen into `configs/radar/demo_operating_point.json` by a selection rule
written before the run.

**The measured point** (`experiments/E1-radar-centre/RESULTS.md`, 200 scenarios, 63 with an H1
event, 2.283 h of benign traffic): `p_raise` 0.030 / `p_clear` 0.018, **2 false alerts in 2.283 h
= 0.88/h**, H1 recall 0.794 [0.683, 0.889] over scenarios, **median lead 11.1 s** (p25-p75
7.4-14.9). SC2's rate leg is met; **SC2's lead leg is not** - recall at lead >= 20 s is 0.000 at
that point, and 20 s of median lead costs 42 false alerts/h. The frozen file records both legs
separately and `sc2_met: false`, so the boolean cannot be quoted as "SC2 met". Moving the volume
onto the radar bought about 8x in false alerts at a comparable lead (E1 at the same `p_raise`:
12.4 s at 7.06/h) and cost H1 recall (0.969 -> 0.794); the mechanism is a hypothesis, not a
finding, because no sweep over the centre offset was run.

No threshold is typed into any source file: `LiveRadarSource` refuses to start without that file,
refuses it if a required key is missing, and refuses it if its `scenario_set_hash` does not match
the geometry the source is running (a threshold does not transfer across geometries). A test
greps the module for `p_raise=`/`p_clear=` literals. The measured false-alert rate, median lead
and experiment id are printed under the alarm box on screen, read from the file (SC5).

**(d) What did NOT change: class perception.** Track P is class-agnostic until Gate G2, so every
target is reported `cls="unknown"`, `class_source="none"`, and the alarm is class-agnostic - **a
bird can raise it.** That is E1's measured H3 nuisance problem, and the UI says it in Turkish next
to the target list. Stage 2 (a micro-Doppler simulator feeding the KTH-trained classifier, with
its own ADR) is where the class comes from; it is not built, and the demo must be presented as
class-agnostic until it is.

**Replay (SC6's replay half, lost in the 2026-12-03 amendment, is back).** A live session writes
every message it sends to `data/sessions/<id>/radar.jsonl` plus a `meta.json` recording the
scenario set, seed, config hashes, operating-point file and git commit. The same page replays it
through the same endpoint with `mode: "replay"` and a REPLAY badge. Two playbacks of one recording
are message-identical (sha256 compared in `tests/unit/test_radar_replay.py`), and the replay path
imports neither the simulator nor the operating-point file, so it still works when the live chain
does not. `data/` is git-ignored: no session is ever committed. The MP4 backup still has no UI
path; a screen recording remains the stand-in.

**Rollback.** One line, `stream/app.py: make_radar_source`'s default `kind` from `"live"` to
`"scenario"` (or `{"source": "scenario"}` in the UI's mode selector, no code change at all). That
restores the scripted, alarm-free tab exactly as it was.

## Reverse the alarm if
Benign traffic in the measured set is families S1-S3 only - straight-line passes. When S5-S8 exist
(approach-and-abort, flocks, degraded sensing) the false-alert rate will be measured again on
them; if it is far above what the frozen point promises, the operating point is re-frozen or the
tab goes back to raising nothing. Equally, if class-aware risk (Stage 2, `E1-class-aware`) does
not reduce nuisance alerts, CLAUDE.md's own kill criterion applies and the tab stays
class-agnostic with the alarm it has.

## Amendment, 2026-12-05 (later): an operator calibration panel on the camera tab, labels only
Owner asked for a manual true/false calibration place on screen, and for the reported false
detections to feed a code update. Two owner decisions followed: the panel goes on the **camera
tab**, and a mark is a **label only** - it never changes a threshold live.

**Why not the radar tab.** Its scene comes from `generate_scenario` and the H1 truth is already
in the oracle (`first_intrusion_time_s`), which is what `E1-radar-centre` measured over 200
scenarios. A hand mark there would measure the operator's agreement with a label the code
already holds, and re-choosing the frozen threshold from a handful of eyeballed live scenes
would replace a 200-scenario measurement with strictly weaker evidence - while silently
invalidating the 0.88 false alerts/h printed next to it.

**Why the camera tab is where marks are worth something.** Real footage, no labels, and three
recorded gaps that need exactly this: **SC8** ("hand-labelled videos"; CLAUDE.md still says
`SC8 hand labels not done`), the missing empty-sky benign set (so false alarms per minute is a
lower bound), and the data gap behind clip `4446375` being named `airplane`. Half of it already
existed: a per-event "yanlış alarm" button and an append-only `events.jsonl`.

**What a mark is.** One append-only JSON line in `data/snapshots/<session>/marks.jsonl`
(`stream/marks.py`): verdict `correct` / `false_alarm` / `missed`, an optional `true_class` from
the detector's four classes plus `cloud` / `other` / `nothing`, an optional note, and - stamped
once in a header line - the clip, model, score threshold, warning config, git commit **and the
clip's split role**. `data/` is git-ignored.

**Rule 11 is enforced by a lookup, not by care.** `eval/video_roles.py` is now the single answer
to "is this clip test data?", read from `visual_split_v1.json` and `docs/data_cards/video_set.md`
(the same role `eval/kth_split.py` plays for KTH recordings). The page shows the role before the
first mark and marks a `test` clip's panel red. `experiments/E-marks/marks_to_labels.py` then
buckets marks by role: `usable` (dev/val), `seen_in_training` (train - usable but optimistic,
not an estimate) and `quarantined` (test by rule 11, and **unrecorded**, because a clip nobody
wrote down cannot be shown to be outside the test set). Quarantined marks are kept and reported,
never deleted - the treatment KTH recording 3 got.

It found a real disagreement on its first run: `video_set.md` rows 17-18 say `dev` while
`visual_split_v1.json` says `train`, and the card's own text agrees with the manifest. Conflicts
now resolve to the strictest claim (`test` > `unrecorded` > `train` > `val` > `dev`), never the
alphabetically first, and the resolver reports every record it matched.

**What marks can and cannot measure, and why no rate is computed.** A person marks what they
notice, so marks judge raised events: that supports **precision**, which the export prints. An
alarm that never came cannot be marked, so misses are under-counted by an unknown amount and any
false-alert **rate** from marks is systematically optimistic. The export therefore sets
`false_alerts_per_hour: null` with the reason attached, the UI says it in Turkish, and a test
asserts the field stays null in every bucket. The `missed` verdict exists so a noticed miss can
be written down; it is a lower bound on misses, never a recall denominator.

**The "code renewal" loop, which exists but goes through an experiment.** marks.jsonl ->
`marks_to_labels.py` (refuses to let quarantined marks choose anything) -> a labelled set -> a
re-run of the sweep under a NEW experiment id with its own pre-registration -> re-freeze. The UI
already reads its numbers from the frozen file, so the screen updates when the freeze does.
`marks_to_labels.py` writes exactly one file, its `--out`, and a test asserts it never mentions
`p_raise`.

**Not built, and not implied:** no retraining from marks, no live sensitivity override (the
owner chose label-only over the session-slider option), and no automatic re-freeze. A labelled
set large enough to re-choose a threshold does not exist yet - this amendment builds the
collection path, not the evidence.

### Correction, same day: the first version of the panel dropped every mark

The owner pressed the buttons and nothing was recorded. Measured rather than guessed: the
server side was fine (a scripted session received `clip_role` and stored two marks, and
`mark_stored` came back both times), and `data/snapshots/*/marks.jsonl` existed only for those
scripted sessions. The fault was mine and it was in the client: `sendMark` required
`ws.readyState === 1`, and the clips are 6-30 s long, so by the time you have looked at an
event thumbnail and chosen a verdict the clip has ended and the socket is closed. Every mark
was dropped with only a line in the status area.

**Marking must not require the player to still be running.** Marks now go to
`POST /api/marks`, keyed by the session id (`started` carries `session_id`), and
`marks.append_mark_for_session` rebuilds the header from the `record: "session"` line the
session already wrote to `events.jsonl` - so a mark made after the clip ended carries the same
clip, model, threshold and warning config, and `session_header` re-resolves the clip role at
mark time either way. The row on screen changes only once the server confirms the write, so the
page never shows a judgement that is not on disk. The WebSocket `mark` message still works
while a session streams. Verified end to end on two clips with the socket already closed.

### Same day: why the video had got slow, and the two changes that fixed it

Profiled per processed frame on a GTX 1650 Max-Q, instead of guessing at the detector:

| clip | decode of skipped frames | detect | jpeg | total | ceiling |
|---|---:|---:|---:|---:|---:|
| 1280x720 @ 30 fps | 8.4 ms | 52.6 ms | 5.3 ms | ~67 ms | 15 fps |
| 3840x2160 @ 25 fps | 35.8 ms | 143.7 ms | 8.5 ms | ~224 ms | **4.5 fps** |

At a 10 fps target the budget is 100 ms, so 4K footage ran at under half speed. Two changes:

1. **`VideoSource.frames(stride)`** advances skipped frames with `grab()`, which does not decode
   the picture or convert its colour (0.1-0.2 ms against 4.2 ms at 720p and 35.8 ms at 4K). The
   loop used to `read()` every frame and discard two of three. **Exact**: a test asserts the
   frames it yields are bit-identical to what `frames()` + `if idx % stride: continue` yielded,
   with the same source indices and the same `t_s`.
2. **`FixedCameraDetector(fast_upload=True)`** moves the uint8 -> float conversion onto the
   device, so a 4K frame crosses the bus as 25 MB of uint8 instead of 300 MB of float32:
   **118.8 ms -> 50.5 ms** per detect call.

Change 2 is **not** bit-identical, and the control arm is what showed it: running the default
path twice gave *exactly* zero difference, so the deviation is real and caused by the change -
CUDA compiles the divide-by-255 as a multiply by the reciprocal. Measured on frames of
`4446375-uhd_3840_2160_25fps.mp4`: boxes move by at most **2.4e-4 px**, scores by at most
**2.2e-6**, and no label changed. That is far below anything the warning chain can see, but it
is not nothing, and the frozen score threshold is 0.7, so a score within 2e-6 of it could flip.

It is therefore **off by default** and the live demo session is the only caller. Every reported
detector number - `detect/benign_eval.py`, `clip_behaviour.py`, `warning_eval.py` and the frozen
test runs - was produced on the exact path and stays on it; a test pins both defaults to False,
pins that `shared()` keys its cache on the flag (so an evaluation script can never be handed the
demo's detector), and pins that the two paths are bit-identical on the CPU, where the CUDA
reciprocal does not apply. The session reports `fast_upload` in its `info()`.

Measured end to end after both changes, through the running server: the 4K clip **224 ms ->
63.5 ms** per frame (4.5 -> 15.7 fps ceiling, now above the 10 fps target), the 720p clip 68.9
-> 49.2 ms. **What was not done:** the frame handed to the detector is still the full-resolution
one, and the detector resizes it internally to 960 px. Pre-resizing on the CPU would be faster
again but changes the detector's input materially, so it needs its own measurement against the
frozen test splits, not a quiet edit.

### Second correction: the fix was on disk and not in the browser

The owner reported the buttons still did nothing. They were half working, and the marks on disk
said why: `data/snapshots/20261205-125200/marks.jsonl` holds three marks written at 12:52:05-11
through the **WebSocket** path, while the server log records no `POST /api/marks` from the
browser at all. So the page was still running the previous `fixed.js` - which means it had
cached `index.html` and never saw the new `?v=4` on the script tag. **Cache-busting by query
string cannot work when the document that carries the query is itself cached**, and bumping the
number again would have been the same bet.

The demo page is now served with `Cache-Control: no-store, must-revalidate`
(`NoStoreStaticFiles`), so a reload always runs the code that is on disk. This is a local
single-user demo: the bytes are free and a stale page is not. `/snapshots` keeps normal
caching, since those JPEGs never change once written. A test asserts the header on `/`,
`/index.html` and `/fixed.js`.

Also from that report: "it does not tell you" was fair - nothing was reported back from disk.
A stored mark now returns `marks_in_file`, counted by re-reading the file, and the panel shows
"N işaret diskte". The run on everything marked so far: **9 marks over 6 clips** (3 correct,
3 false_alarm, 3 noticed misses), 8 usable with precision 0.600 over 5 clips and 1 quarantined -
the quarantined one being the owner's uploaded `vecteezy_ai-powered-autonomous-drone...` clip,
which `video_set.md` records as **test**.

### What the owner's first 15 marks said, and the one code change they earned

Yes, marks accumulate: by 2026-12-05 there were **15 reduced marks over 10 clips** (3 correct,
8 false_alarm, 4 noticed misses). Joining each mark to the event it judges changed the reading
completely, and showed a design fault in this panel rather than in the detector.

**Every marked event is level BİLGİ and out of zone. Not one ALARM has been marked.** So no
false *alarm* has been reported at all - the marks are about the lowest tier, which only says
"an object was seen".

And in **6 of the 8** marks stored as `false_alarm`, the `true_class` the owner chose is itself
a detector class: `vecteezy_drone-flying-over-green-fields` called `airplane` at 0.88,
`vecteezy_ai-powered-autonomous-drone` called `helicopter` at 0.89, `95010-644716378` called
`bird` at 0.58 when it was a helicopter. The owner was not reporting phantom objects; they were
reporting **wrong names**. The panel had no way to say that, so "false alarm" was the only
button available.

That distinction is not cosmetic. A labelled set that counts class errors as false positives
pushes a future score threshold **up**, suppressing exactly the drones this project exists to
warn about - the opposite of what the marks are asking for. So:

- `marks.py` gains a fourth verdict, **`wrong_class`** (object real, name wrong), which requires
  `true_class` - "not this" trains nothing.
- The panel now offers three judgements: **✓ Doğru**, **✗ Sınıf yanlış** (+ the real class,
  refused without one), **✗ Hiçbir şey yoktu** (cloud, empty sky), with the reason printed above
  the buttons.
- `marks_to_labels.py` re-reads the marks written before this existed (`effective_verdict`: a
  stored `false_alarm` whose `true_class` is a detector class is read as `wrong_class`;
  `cloud` / `other` / `nothing` / none stay false alarms) and reports **two** precisions instead
  of one. The stored line is never rewritten, and `verdicts_as_stored` is kept beside the read
  verdicts so the rule is auditable.

The same 15 marks, under the corrected reading (usable bucket, roles dev/val, 10 marks over 6
clips): **detection precision 0.857, class precision 0.500**, 3 wrong-class (all really drones),
3 noticed misses. The single-number version said "precision 0.429", which reads as a detector
firing at nothing. It is the opposite: the detector almost always has a real object and gets its
name wrong half the time. That is the `4446375` close-range-quadcopter data gap already recorded
in CLAUDE.md, now confirmed by hand on three more clips.

**What these marks still cannot do:** re-choose a threshold or retrain. 10 usable marks over 6
clips is far too little, they are event-level judgements rather than frame-level boxes, and the
evidence points at training data (no close-range quadcopter footage) rather than at a threshold.
The honest next step is more marks on `dev`/`val` clips, then a pre-registered re-run - not a
quiet edit to a number.

---

## Amendment 2026-12-05 (later still): the radar tab runs at 5 Hz, the sweep line is decoupled, and the display zooms to 200 m

**Owner request.** "Radar sayfasında 360 dereceyi çok hızlı tarıyor, hedefler donarak hareket
ediyor, bir akışta gitmiyor" and "korunan alan 60 metre olsun iyi ama çok küçük gösterilmiş,
yani FOV 200 metre olsun".

**What was measured before anything changed.** The complaint was two symptoms of **one number**.
`drawSweep` completed exactly one revolution per `scan_period_s`, so at 2 Hz the line spun twice
a second (the "too fast") *and* the blips updated at that same 2 Hz (the "frozen jumps"). No
interpolation existed anywhere, and still does not.

**Owner decision:** separate them — data at 5 Hz, the sweep line at a fixed ~1 rev/s — knowing it
forces the frozen alarm threshold to be re-measured.

### 1. A guard hole closed first

`scan_hz` was **not** in `ScenarioSetConfig.config_hash()`, and the live source compared only
`scenario_set_hash`. So a scan-rate change would have passed the operating-point check silently
— while the hysteresis is counted in **scans, not seconds** (`k_raise`, `RiskConfig.m_clean`,
`min_hold_scans`, `n_hits_to_confirm`). The frozen file now records `scan_hz` and every
scan-counted parameter, the source **refuses to start** on a mismatch, and
`airews.eval.scan_rate` rescales the counts to the same wall-clock window (`ceil`, identity at
2 Hz). A file frozen before this exists records no `scan_hz` and is assumed to be the 2 Hz run.

### 2. The re-measurement, and a prediction that was wrong

`E1-radar-5hz` (200 scenarios, 60,000 frames, 3,519 s; same `scenario_set_hash` as
E1-radar-centre, so only the rate moved). The pre-registration predicted the false-alert rate
would **rise**; it **fell at every operating point, by 2× to 6×**.

The explanation, demanded by the pre-registration rather than quietly accepted: rescaling
preserved each window's *duration*, not its sample count, so the advisory tier went from **2
consecutive samples in 1.0 s to 5 consecutive in 1.0 s**. Five consecutive noise excursions are
far rarer than two over the same second. The same mechanism costs recall at conservative
thresholds, where a genuine but marginal event must also sustain five in a row.

### 3. A second, finer grid — because the first one's answer was a gridding artefact

The coarse grid had nothing between `p_raise` 0.020 (1.75 fa/h) and 0.030 (0.00 fa/h), so the
rule had to take 0.030 and the demo shipped at **0.00 fa/h against a bar of 1.0**, leaving recall
and lead on the table. That point was **not** read off the existing curve: `E1-radar-5hz-fine` is
a separate experiment whose pre-registration was written first, fixed the grid (0.021–0.029) in
advance, forbade mixing the two grids, and committed to keeping the incumbent if nothing beat it.

**Shipped point, by the same rule and the same code** (`--final` on the 5 Hz freeze script, not a
copy):

| | 2 Hz | 5 Hz coarse | **5 Hz fine (shipped)** |
|---|---:|---:|---:|
| `p_raise` | 0.030 | 0.030 | **0.025** |
| false alerts/h | 0.88 | 0.00 | **0.00** |
| H1 recall | 0.794 | 0.619 | **0.714** |
| median lead | 11.1 s | 8.6 s | **10.7 s** |

**Prediction 2 of that run failed:** no point reached recall ≥ 0.75 at ≤ 1 fa/h. The grid *was*
costing recall, but the rest of the gap to 2 Hz's 0.794 is the consecutiveness cost, not a grid
artefact. And the grid is now **finer than the data can resolve** — 0.025 and 0.027 give
identical numbers, as do 0.021 and 0.023 — so the frozen value is a point on a plateau, not an
optimum, and **no third grid will be run.**

### 4. Display zoom: drawing only

The PPI defaults to a **200 m** display zoom (selectable 200 / 500 / 1000 m). The chain still
renders and detects to 1000 m on E1's grid — the frozen threshold belongs to that geometry and
must not move. Targets outside the zoom stay in the target table and are counted on the canvas
("görüş dışı: N"), never silently clipped, and the caption says the zoom is display-only.

### 5. What did not change

- **SC2 is still not met**, and the frozen file says so in two separate booleans plus the raw
  number. An SC2 bug was found while freezing: both freeze scripts tested the recall leg as
  `> 0.0`, which passed silently only because the 2 Hz run measured exactly 0.000; the 5 Hz run's
  0.016 — **one event scenario of 63** — flipped `sc2_met` to `True`. Both now compare against an
  explicit `[A]` floor of 0.40, half the geometric ceiling. The 2 Hz verdict is unchanged.
- **Track P stays class-agnostic**, so a bird can still raise the alarm, and the UI says so in
  Turkish. No class reaches the risk engine (rule 7), which is also what protects the
  freshly-measured rate.
- No interpolation of blips between frames.
- Live cost measured, not assumed: **27.9 ms median per scan** (p95 33.7) against a 200 ms
  budget, and the ~35 kB developer heatmap payload is throttled to every second tick, so the
  higher rate does not multiply wire traffic. Replay verified at 5 Hz (12 recorded → 12 played).

---

## Amendment 2026-12-05 (fourth): the radar tab names its targets, from a measured classifier

**Owner request.** "bilinmeyen etiketleri kuş drone helikopter ve uçak olarak sınıflandırılmasını
istiyorum." Every target in the radar tab read `bilinmeyen`, because Track P has been
class-agnostic since it was built.

**Decision.** The tab names its targets from `experiments/E-radar-class-v1`, whose
pre-registration was written before any model was fitted. Four rules are part of the decision,
not decoration:

1. **Three names, not four.** The radar chain measures range, azimuth, speed and SNR. It has no
   elevation (so altitude, the generator's cleanest separator, is unobservable and three
   features were deleted before fitting) and **no rotor micro-Doppler**, which is the cue that
   separates a helicopter from an aeroplane. So the classes are `drone`, `bird` and `manned`,
   and the page says in Turkish that helicopter and aeroplane are not distinguished. Splitting
   them would be a coin flip dressed as a measurement. The **camera** tab does name all four,
   because an RGB detector can see the airframe; that asymmetry is now visible on screen.
2. **The classifier that ships is the one that won its pre-registered comparison**, and it is
   the rule-based `KinematicBaseline`: the fitted logistic regression lost by 0.018 macro-F1
   against a +0.03 bar, so rule 9 dropped it and the negative result is reported.
3. **The class is a display, never a decision.** It does not reach the forecaster, the risk
   engine or the alarm. `tests/unit/test_radar_class_wiring.py::test_naming_targets_changes_no_alarm`
   runs the live chain twice over 24 scans, with and without the classifier, and asserts the
   alarm stream is identical. This is what keeps the frozen "0.00 false alerts/h" printed beside
   the alarm true of the running system: that number was measured on a class-agnostic chain.
4. **No name without evidence.** The threshold-style discipline applies: the model is read from
   `configs/radar/demo_class_model.json`, frozen by
   `experiments/E-radar-class-v1/freeze_class_model.py`, and the page prints the arm, the
   experiment id and the measured validation macro-F1 from that file. A track is not named
   before it has the 4 observations a training row needed, and the table prints the confidence
   and how many scans each name rests on.

**A guard fired during the work, and it was right.** The first run used the default scenario set
(`P1-v1`, volume 150 m north); the demo runs `P2-radar-centre-v1` with the volume on the radar.
The live source refused the frozen model, because the generator places intruders so that they
enter the volume and everything else so that it clears the volume, so moving the volume changes
the trajectories - and `range_mean_m` is one of the 13 features. The pre-registration was
therefore amended and applied verbatim a second time to the demo's geometry
(`experiments/E-radar-class-v1-demoset`); the first run is kept unchanged and both are reported.

**Softer than the operating point, on purpose.** A missing or mismatched *threshold* file makes
the source refuse to start, because a wrong threshold silently invalidates a measured
false-alert rate. A missing *class model* only means fewer names: the tab falls back to
`bilinmeyen` everywhere and keeps working. A mismatched one is still refused.

**Reverse if** the owner wants the tab class-agnostic again: delete
`configs/radar/demo_class_model.json`. Nothing else changes, and a test
(`test_no_file_means_no_class_and_the_tab_still_runs`) pins that path.

---

## Amendment 2026-12-05 (fifth): one stylesheet, one caption per panel

**Owner request.** "frontend designı çok kötü her yerde açıklama yazısı var uzun uzun ve renkler
desenle falan kötü bunu düzelt."

**What was wrong, measured.** The page carried **two** stylesheets at once: `apps/web/style.css`
was still the light "aeronautical chart" theme of the motion-first page removed on 2026-12-03
(about 400 lines of rules matching nothing), while `index.html` carried its own dark theme
inline. The caption colour `#4a5a6d` measures a sound **6.27:1** on the light body it was written
for and **2.43:1** on the dark panels it actually sat on, against a 4.5:1 floor. Every panel also
carried four to six lines of justification prose.

**Decision.** One stylesheet for the current page, a dark instrument console built around the two
canvases (which are near-black and cannot change), with the accents the canvas drawing code
already uses - amber target, crimson alarm, magenta protected volume - so the panel and the
picture agree. Every ratio in the token block is measured, not estimated.

**One visible caption per panel; every longer justification moves into a `details.why`
disclosure.** Measured on the markup: visible text **3,584 -> 1,375 characters (-62%)** while
total text went **up** by 122, because nothing was deleted - it moved one click away. The
statements this project requires to be visible stay visible as single lines: the SİMÜLASYON
banner, the clip role, what the class means, and that marks are labels only.

**Reverse if** a reader cannot find a qualification that used to be on the panel. The rule then
is to shorten the sentence, not to delete the disclosure.

---

## Amendment 2026-12-05 (sixth): the radar panel loses its prose, and the stage images run in step with the radar

**Owner request**, after seeing the fifth amendment's page: remove the block of text on the radar
tab (the frozen operating point, the class note and the simulation sentence were all printed on
the panel at once), remove the "record the session" checkbox, and make the CFAR open/close images
legible — "aşırı [fazla] rastgele noktalar var ... radarla paralel gitsin".

**Decisions.**

1. **The panel keeps the SİMÜLASYON stamp and nothing else in prose.** The explanation of what
   the scene is, the frozen operating point with its measured false-alert rate, and the class
   note all move into disclosures. None is deleted: SC5 requires the numbers to be reachable,
   not printed over the scope. The class note was being rendered **twice** (once under the alarm
   and once in the class disclosure); that duplication is gone.
2. **Recording is always on**, and the checkbox is gone. It is what SC6's replay half rests on,
   it writes to git-ignored `data/sessions/`, and the session id still appears in the status
   line so a recording can be found and replayed.
3. **The developer payload rides every scan** instead of every second one. The throttle is kept
   as one constant (`RADAR_DEV_TARGET_S = 0.0`) so a slower machine can get it back. Affordable
   by measurement, not by assumption: 30 ms of chain plus **9 ms** of encoding against a 200 ms
   budget at 5 Hz, and ~175 kB/s over a loopback socket. The panel's purpose is to show the scan
   the blips came from, and at half rate every other picture belonged to a scan nobody saw.
4. **The stage images are two per row instead of four**, pixel-exact (never smoothed: a smoothed
   mask is a different mask), each labelled with its stage number and what it does, and the
   **cell counts per stage are printed** (`cells` in the payload): CFAR → opening → closing →
   components → plots.

**What the "random dots" actually are, measured over 20 live scans rather than explained away.**
The first version of this amendment captioned them "expected noise at the nominal 1e-4", which
was wrong by a factor of ~18 and was caught by measuring before shipping the sentence:

| | cells per scan |
|---|---:|
| CFAR-flagged, scene with 4 targets | **184** |
| …within 4 cells of a target | 44 |
| …further away, but within ±2 azimuth cells of a target's bearing | **133 (95% of the rest)** |
| …aligned with no target at all | **6.1** → rate **8.47e-5** (nominal 1e-4) |
| CFAR-flagged on a target-free frame of the same config | 7.9 → **1.10e-4** |
| surviving the opening | ~33, which are the four target cores |

So the busy mask is **the targets' own range sidelobes**, a property of the renderer's point
spread, and the CFAR's false-alarm rate is what it claims. SC7 is not contradicted. The caption
now says this, with its sample size.

**Reverse if** the developer panel costs too much on a slower machine: raise
`RADAR_DEV_TARGET_S` back to 0.5.

---

## Amendment 2026-12-06 (seventh): the developer panel is rebuilt around the plots

**Owner request.** "Geliştirici panelindeki CFAR zinciri görünümünü yeniden tasarla. İşleme
algoritmasını değiştirme, yalnız gösterimi değiştir." With a specification: one power map on top
with range and azimuth (0–360°) axes and the plots marked T1, T2…; below it one row per plot with
Power / CFAR / Opening / Closing cutouts of about 21×21 cells, upscaled without smoothing; each
step coloured against the previous one — surviving white, removed red, added green; the number of
CFAR cells that never became a plot written separately; "değişiklik yok" where a step changed
nothing; and a note under the radar display when plots fall outside the display range.

**Why the old view had to go.** It showed four full-frame masks at 200 × 360 cells, where one
flagged cell is about one screen pixel. The 2026-12-05 amendment had already enlarged them and
added per-stage counts, and the counts are what made them readable at all — the pictures
themselves could not answer "what did the chain do to *that* target".

**Decision.** `eval/dev_stage_view.py` (new, pure functions) plus an extended
`developer_view` payload and a rebuilt panel. Four properties are part of the decision:

1. **Display only, and pinned.** Every cutout is a window of the `RadarFrameStages` arrays the
   chain already produced for the scan on screen. Nothing is re-run and no parameter is read
   except `min_area_cells`, to reproduce which components became plots.
   `tests/unit/test_dev_cutouts.py::test_a_cutout_is_exactly_the_stage_window` decodes the PNG
   the server sent and compares it pixel for pixel with `diff_image` of the same window, so a
   change in CFAR, morphology or the component rule shows up here as a changed cutout.
2. **The window is clipped, never wrapped**, including at the ±180° azimuth seam, because the
   chain does not wrap that seam either (`imgproc.components`: "no azimuth wrap-around is
   assumed"). Wrapping would draw a neighbourhood the chain never considered. The payload
   records `clipped` and the row says so.
3. **The 0–360° axis is honest about being a re-arrangement.** The server's image keeps the
   grid's own −180…+180 column order; the page blits it in **two halves** so the axis reads
   0→360 left to right, with smoothing off. A single `drawImage` with relabelled ticks would
   have made the labels and the pixels disagree, which a test now forbids.
4. **The full-frame masks move into a collapsed block**, not out of the payload: the measured
   figure that lives with them (95% of the flagged cells away from a target are the targets' own
   range sidelobes) stays attached to the pictures it describes.

**What the new view measured on its first day, which the old one could not show.** Over 300
scans and 956 plot windows:

| step | windows it changed | cells |
|---|---:|---|
| opening | **93.0%** | −2,395 |
| closing | **0.7%** | −7, and **+0** |

So on this configuration the **closing stage does essentially nothing for the targets** — it
never added a cell in 956 windows, and the seven cells it removed are consistent with the open
border defect F-12-07 (closing is a dilation followed by an erosion, and that erosion eats cells
at an image edge). That link is a **hypothesis**, not a measurement: nothing here checks where
those seven cells were.

**Reverse if** the panel costs too much: the payload grew 35 → 47 kB per scan (21×21 PNGs), and
`RADAR_DEV_TARGET_S` still throttles the whole developer payload from one constant.

---

## Amendment 2026-12-06 (eighth): a soft cream / bordeaux / mint palette

**Owner request.** "Arayüzün tema rengini daha soft renkler yap, krem bordo mint yeşili gibi."

**Decision.** The dark instrument console of 2026-12-05 is replaced by a light one: cream page
(`#f3ece1`), warm off-white panels (`#fbf7f0`), warm dark brown text, **bordeaux** (`#7b2d3b`)
for primary actions, links and the alarm tier, **mint** (`#1f7a5c`) for confirmed/correct/stored,
and a warm **ochre** (`#6f4a05`) for the caution tier.

**Every ratio is measured, not estimated**, because the previous theme shipped with four
estimated contrast figures and three of them were wrong:

| | on `--card` |
|---|---:|
| `--ink` #3a2b2b | **12.60** |
| `--dim` #6b5a52 | **6.13** |
| `--faint` #7d6a60 | **4.79** (above the body-text floor, unlike the 3.78 of the first draft) |
| `--bordeaux` #7b2d3b | **8.62** |
| `--mint` #1f7a5c | **4.92** |
| `--ochre` on `--ochre-fill` | **6.47** |
| cream on bordeaux (alarm) | **8.62** |

**The canvases stay dark** and that is deliberate: the PPI, the camera frame and the mask
cutouts are pictures, and `--night` is now a warm charcoal (`#2a2420`) so a dark picture on a
cream page reads as a panel rather than as a leftover from another theme. The overlay colours
the drawing code uses (amber target, crimson plot, magenta zone) are unchanged, because they are
read on those dark canvases and still match what the legends say.

Panels gain a visible edge (`--line` measures 1.62 against `--card`, and card-against-page is
only 1.1), so the layout does not rely on a fill difference the eye cannot see.

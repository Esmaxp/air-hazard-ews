"""KTH 77 GHz FMCW loader: ADR-002 label map, per-recording cache, `RawSegment`s.

Dataset: "Radar measurements on drones, birds and humans with a 77GHz FMCW
sensor", Karlsson (KTH), Zenodo 10.5281/zenodo.5511912 v1.0, file
`data_SAAB_SIRS_77GHz_FMCW.mat`, CC BY 4.0 (attribution required; cite
Karlsson, Jansson, Hamalainen, RadarConf 2022). Full provenance, checksums and
measured counts: `docs/data_cards/kth_77ghz.md` (task T-6-10).

Access model, and why there is a cache
--------------------------------------
The `.mat` is a MATLAB 5.0 file whose single variable is one `miCOMPRESSED`
(zlib) element, so *no* reader can seek to one recording: see
`airews.data.kth_matfile`. Two consequences, both measured in T-6-10 and
recorded in the data card:

- `scipy.io.loadmat` materialises all 130x6 cells at once: **measured 13.3 s
  and 1,564 MB peak working set** (commit peak 1,760 MB) on the project
  machine, so it does fit, but every pass pays that price and holds the whole
  dataset resident.
- The streaming reader in `kth_matfile` walks the same bytes at ~120 MB peak
  RSS, but still has to inflate the whole stream (~18 s) for a late cell.

So `build_cache` runs **once** and writes one `.npy` per recording plus one
small JSON index. After that, `iter_segments(recording_id, ...)` memory-maps a
single recording file: no inflate, no 1.5 GB read, and a per-segment slice is
contiguous. Nothing downstream of this module ever opens the `.mat`.

Label map (ADR-002 Section 2) -- implemented here, decided there
---------------------------------------------------------------
| raw label                      | split group | classifier class | role        |
|--------------------------------|-------------|------------------|-------------|
| D1..D6                         | drone       | "drone"          | classifier  |
| seagull, black-headed gull,    | bird        | "bird"           | classifier  |
| pigeon, raven, heron           |             |                  |             |
| seagull and black-headed gull  | bird        | "bird" + flag    | classifier  |
| human_walk, human_run          | human       | None             | frozen OOD  |
| CR                             | reflector   | None             | calibration |

`classifier_class` is `None` for humans and the corner reflector because
ADR-002 Section 2b/2c make them *not* classifier classes (`ProjectClass` in
`contracts._base` is `drone|bird` only). `group` is the coarser label used for
recording-level, class-balanced splitting, which is why "human" and
"reflector" still have a name: `eval/splits.split_kth_recordings` needs a
`Mapping[int, str]`, and ADR-002 Section 3 keeps human/CR recordings out of
train/val/test. This module supplies that mapping (`group_of_recording`); it
does not build the split (T-6-11, owner `eval-bench`).

Assumptions:
- [A] A segment's 1280 complex samples are stored as 5 consecutive blocks of
  256 azimuth samples (range cell 0 first), i.e. `column.reshape(5, 256)` in C
  order. Checked empirically in T-6-10: under this reshape the per-range-cell
  mean power peaks at the centre cell (index 2) for target recordings, which is
  what a target-centred dataset must look like; under the interleaved
  alternative it does not. Numbers in the data card.
- [A] `recording_id` is the 0-based row index of the cell matrix (ADR-002
  Section 3, as corrected by T-0-02c F-07), and cells are stored column-major,
  so linear cell index k is (row k % 130, column k // 130).
- [A] Column 3 (range to the centre range cell) and column 4 (time) are
  per-segment vectors, column 5 (paper split) is per-segment `uint8` in 1..3
  and column 6 (edge flag) is a per-segment `bool`. Measured, not assumed from
  the paper: see `docs/data_cards/kth_77ghz.md`.
- [A] The cache stores `complex128`, the file's own dtype, so a cached
  recording is bit-identical to what `scipy.io.loadmat` returns. Downcasting to
  `complex64` would halve the cache but is left to the consumer (T-6-12), which
  knows its own precision needs.
- [A] The column-5 paper split is carried through to `RawSegment.paper_split`
  for comparison with the paper only. It is never our split (CLAUDE.md rule 6);
  `paper_split_spans_recordings` demonstrates why.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from datetime import UTC
from pathlib import Path
from typing import Any, Literal

import numpy as np

from airews.data.kth_matfile import iter_cell_array
from contracts import RawSegment
from contracts._base import ProjectClass
from contracts.signal import (
    KTH_AZIMUTH_SAMPLES,
    KTH_N_RECORDINGS,
    KTH_RANGE_CELLS,
)

__all__ = [
    "CACHE_VERSION",
    "DATASET_VERSION",
    "KthDataMissingError",
    "KthLabel",
    "KthUnknownLabelError",
    "RAW_LABEL_MAP",
    "RecordingMeta",
    "build_cache",
    "cache_dir_for",
    "counts_by_group",
    "counts_by_raw_label",
    "group_of_recording",
    "label_for",
    "load_index",
    "mat_path_for",
    "open_recording",
    "paper_split_spans_recordings",
    "iter_segments",
    "resolve_data_root",
]

#: Pinned source identity. Verified on the Zenodo record page 2026-11-26 and
#: measured locally 2026-12-02 (lead: md5; T-6-10: size, MAT version, contents).
DATASET_VERSION = "kth-77ghz-v1.0"
SOURCE_FILENAME = "data_SAAB_SIRS_77GHz_FMCW.mat"
SOURCE_MD5 = "5d4f212f27811a0b86049701894e1d46"
SOURCE_BYTES = 1_500_217_675

#: Bumped whenever the cache layout changes, so a stale cache is never read.
CACHE_VERSION = "v1"

SEGMENT_SAMPLES = KTH_RANGE_CELLS * KTH_AZIMUTH_SAMPLES  # 1280

SplitGroup = Literal["drone", "bird", "human", "reflector"]
LabelRole = Literal["classifier", "ood", "calibration"]


class KthDataMissingError(FileNotFoundError):
    """A KTH source file or cache is absent; the message names the path."""


class KthUnknownLabelError(KeyError):
    """A raw label is not in the ADR-002 label map (never silently mapped)."""


@dataclass(frozen=True)
class KthLabel:
    """The ADR-002 reading of one raw KTH label."""

    raw_label: str
    group: SplitGroup
    classifier_class: ProjectClass | None
    mixed_species: bool
    role: LabelRole


def _lab(
    raw: str,
    group: SplitGroup,
    classifier_class: ProjectClass | None,
    role: LabelRole,
    *,
    mixed_species: bool = False,
) -> KthLabel:
    return KthLabel(raw, group, classifier_class, mixed_species, role)


#: ADR-002 Section 2, keyed by the exact raw label strings found in the file
#: (all 15 measured in T-6-10; none is a guess).
RAW_LABEL_MAP: dict[str, KthLabel] = {
    "D1": _lab("D1", "drone", "drone", "classifier"),
    "D2": _lab("D2", "drone", "drone", "classifier"),
    "D3": _lab("D3", "drone", "drone", "classifier"),
    "D4": _lab("D4", "drone", "drone", "classifier"),
    "D5": _lab("D5", "drone", "drone", "classifier"),
    "D6": _lab("D6", "drone", "drone", "classifier"),
    "seagull": _lab("seagull", "bird", "bird", "classifier"),
    "black-headed gull": _lab("black-headed gull", "bird", "bird", "classifier"),
    "pigeon": _lab("pigeon", "bird", "bird", "classifier"),
    "raven": _lab("raven", "bird", "bird", "classifier"),
    "heron": _lab("heron", "bird", "bird", "classifier"),
    "seagull and black-headed gull": _lab(
        "seagull and black-headed gull", "bird", "bird", "classifier",
        mixed_species=True,
    ),
    "human_walk": _lab("human_walk", "human", None, "ood"),
    "human_run": _lab("human_run", "human", None, "ood"),
    "CR": _lab("CR", "reflector", None, "calibration"),
}


def label_for(raw_label: str) -> KthLabel:
    """Map a raw KTH label to its ADR-002 reading. Pure function.

    Matching ignores surrounding whitespace and case (MATLAB char cells have
    been seen padded), but never guesses: an unrecognised label raises
    `KthUnknownLabelError` rather than falling back to a class.
    """
    key = " ".join(raw_label.split()).strip()
    label = RAW_LABEL_MAP.get(key)
    if label is None:
        lowered = key.lower()
        for candidate, value in RAW_LABEL_MAP.items():
            if candidate.lower() == lowered:
                label = value
                break
    if label is None:
        raise KthUnknownLabelError(
            f"raw label {raw_label!r} is not in the ADR-002 KTH label map "
            f"(known: {sorted(RAW_LABEL_MAP)}). A new label needs an ADR, "
            "not a default class."
        )
    return label


# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #


def resolve_data_root(data_root: str | Path | None = None) -> Path:
    """Resolve the data root, with the house convention of `visual_dataset`.

    Explicit argument, else `AIREWS_DATA_ROOT`, else `<repo>/data`. Reused (not
    reimplemented) so every loader in `airews.data` agrees on where data lives;
    the error message is KTH-specific.
    """
    from airews.data.visual_dataset import resolve_data_root as _shared

    try:
        return _shared(data_root)
    except FileNotFoundError as exc:
        raise KthDataMissingError(
            f"{exc}. KTH expects <data_root>/kth/{SOURCE_FILENAME}; see "
            "docs/data_cards/kth_77ghz.md."
        ) from exc


def mat_path_for(data_root: str | Path) -> Path:
    """`<data_root>/kth/data_SAAB_SIRS_77GHz_FMCW.mat`."""
    return Path(data_root) / "kth" / SOURCE_FILENAME


def cache_dir_for(data_root: str | Path) -> Path:
    """`<data_root>/kth/cache/<CACHE_VERSION>` (git-ignored; never committed)."""
    return Path(data_root) / "kth" / "cache" / CACHE_VERSION


def _recording_filename(recording_id: int) -> str:
    return f"rec_{recording_id:03d}.npy"


# --------------------------------------------------------------------------- #
# Cache index
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class RecordingMeta:
    """Everything about one recording except its complex samples."""

    recording_id: int
    raw_label: str
    group: SplitGroup
    classifier_class: ProjectClass | None
    mixed_species: bool
    n_segments: int
    data_file: str
    data_sha256: str
    range_m: np.ndarray  # (n_segments,) float64, metres to the centre range cell
    t_s: np.ndarray  # (n_segments,) float64, seconds
    paper_split: np.ndarray  # (n_segments,) uint8 in {1, 2, 3}; comparison only
    edge_flag: np.ndarray  # (n_segments,) bool, field-of-view edge (noise-filled)

    @property
    def n_edge_segments(self) -> int:
        return int(np.count_nonzero(self.edge_flag))


@dataclass(frozen=True)
class CacheIndex:
    """The parsed `index.json` of a per-recording cache."""

    cache_dir: Path
    cache_version: str
    dataset_version: str
    source_filename: str
    source_md5: str
    source_bytes: int
    source_md5_verified: bool
    created_utc: str
    recordings: tuple[RecordingMeta, ...]

    def __post_init__(self) -> None:
        ids = [r.recording_id for r in self.recordings]
        if len(set(ids)) != len(ids):
            raise ValueError("cache index contains a duplicate recording_id")

    @property
    def n_segments(self) -> int:
        return sum(r.n_segments for r in self.recordings)

    def meta(self, recording_id: int) -> RecordingMeta:
        for rec in self.recordings:
            if rec.recording_id == recording_id:
                return rec
        raise KeyError(
            f"recording_id {recording_id} is not in the cache at {self.cache_dir}"
        )


def _index_path(cache_dir: str | Path) -> Path:
    return Path(cache_dir) / "index.json"


def load_index(cache_dir: str | Path) -> CacheIndex:
    """Read the cache index written by `build_cache`.

    Raises `KthDataMissingError` naming the expected path if the cache has not
    been built, so the caller can print a build instruction instead of a bare
    `FileNotFoundError` on an internal path.
    """
    cache_dir = Path(cache_dir)
    path = _index_path(cache_dir)
    if not path.is_file():
        raise KthDataMissingError(
            f"KTH cache index not found: {path}. Build it once with "
            "`python -m airews.data.kth build --data-root <dir>` "
            "(one streaming pass over the .mat, see docs/data_cards/kth_77ghz.md)."
        )
    raw = json.loads(path.read_text(encoding="utf-8"))
    if raw.get("cache_version") != CACHE_VERSION:
        raise KthDataMissingError(
            f"cache at {cache_dir} has version {raw.get('cache_version')!r}, "
            f"this code expects {CACHE_VERSION!r}; rebuild it."
        )
    recordings = tuple(
        RecordingMeta(
            recording_id=int(r["recording_id"]),
            raw_label=str(r["raw_label"]),
            group=r["group"],
            classifier_class=r["classifier_class"],
            mixed_species=bool(r["mixed_species"]),
            n_segments=int(r["n_segments"]),
            data_file=str(r["data_file"]),
            data_sha256=str(r["data_sha256"]),
            range_m=np.asarray(r["range_m"], dtype=np.float64),
            t_s=np.asarray(r["t_s"], dtype=np.float64),
            paper_split=np.asarray(r["paper_split"], dtype=np.uint8),
            edge_flag=np.asarray(r["edge_flag"], dtype=bool),
        )
        for r in raw["recordings"]
    )
    for rec in recordings:
        for field_name in ("range_m", "t_s", "paper_split", "edge_flag"):
            got = len(getattr(rec, field_name))
            if got != rec.n_segments:
                raise ValueError(
                    f"recording {rec.recording_id}: {field_name} has {got} values "
                    f"but n_segments is {rec.n_segments}"
                )
    return CacheIndex(
        cache_dir=cache_dir,
        cache_version=str(raw["cache_version"]),
        dataset_version=str(raw["dataset_version"]),
        source_filename=str(raw["source_filename"]),
        source_md5=str(raw["source_md5"]),
        source_bytes=int(raw["source_bytes"]),
        source_md5_verified=bool(raw["source_md5_verified"]),
        created_utc=str(raw["created_utc"]),
        recordings=recordings,
    )


# --------------------------------------------------------------------------- #
# Reading segments (the hot path for T-6-12 / T-6-13)
# --------------------------------------------------------------------------- #


def open_recording(
    recording_id: int,
    cache_dir: str | Path,
    *,
    index: CacheIndex | None = None,
    mmap: bool = True,
) -> tuple[np.ndarray, RecordingMeta]:
    """Return `(samples, meta)` for one recording.

    `samples` has shape `(n_segments, 5, 256)`, dtype `complex128`, and is
    memory-mapped read-only by default: opening a recording costs no inflate
    and no full read, and `samples[i]` is one contiguous segment.
    """
    index = index if index is not None else load_index(cache_dir)
    meta = index.meta(recording_id)
    path = Path(index.cache_dir) / meta.data_file
    if not path.is_file():
        raise KthDataMissingError(
            f"cached recording {recording_id} missing: {path} "
            "(the index lists it; rebuild the cache)"
        )
    samples = np.load(path, mmap_mode="r" if mmap else None)
    expected = (meta.n_segments, KTH_RANGE_CELLS, KTH_AZIMUTH_SAMPLES)
    if samples.shape != expected:
        raise ValueError(
            f"cached recording {recording_id}: shape {samples.shape}, expected {expected}"
        )
    return samples, meta


def iter_segments(
    recording_id: int,
    cache_dir: str | Path,
    *,
    index: CacheIndex | None = None,
    include_edge: bool = True,
    segment_indices: Mapping[int, Any] | range | list[int] | None = None,
) -> Iterator[RawSegment]:
    """Yield `contracts.RawSegment`s of one recording, in file order.

    Per recording by construction -- there is deliberately no "load everything"
    mode, so T-6-12/T-6-13 can stream (task T-6-10).

    `include_edge=False` drops column-6 edge-flagged segments, which ADR-002
    Section 3 excludes from *training*. The default keeps them, because the
    same loader serves the edge-provenance analysis; the training caller opts
    out explicitly rather than relying on a default.
    """
    samples, meta = open_recording(recording_id, cache_dir, index=index)
    wanted = range(meta.n_segments) if segment_indices is None else segment_indices
    for i in wanted:
        if not include_edge and bool(meta.edge_flag[i]):
            continue
        yield RawSegment(
            data=np.asarray(samples[i]),
            range_m=float(meta.range_m[i]),
            t_s=float(meta.t_s[i]),
            edge_flag=bool(meta.edge_flag[i]),
            raw_label=meta.raw_label,
            mixed_species=meta.mixed_species,
            recording_id=meta.recording_id,
            segment_idx=int(i),
            paper_split=int(meta.paper_split[i]),
            dataset_version=DATASET_VERSION,
        )


# --------------------------------------------------------------------------- #
# Summaries (the numbers in the data card come from here)
# --------------------------------------------------------------------------- #


def group_of_recording(index: CacheIndex) -> dict[int, str]:
    """`{recording_id: split group}` for `eval.splits.split_kth_recordings`."""
    return {r.recording_id: r.group for r in index.recordings}


def counts_by_raw_label(index: CacheIndex) -> dict[str, dict[str, int]]:
    """Per raw label: recordings, segments, edge-flagged segments."""
    out: dict[str, dict[str, int]] = {}
    for rec in index.recordings:
        row = out.setdefault(
            rec.raw_label, {"recordings": 0, "segments": 0, "edge_segments": 0}
        )
        row["recordings"] += 1
        row["segments"] += rec.n_segments
        row["edge_segments"] += rec.n_edge_segments
    return dict(sorted(out.items()))


def counts_by_group(index: CacheIndex) -> dict[str, dict[str, int]]:
    """Per ADR-002 split group: recordings, segments, edge-flagged segments."""
    out: dict[str, dict[str, int]] = {}
    for rec in index.recordings:
        row = out.setdefault(
            rec.group, {"recordings": 0, "segments": 0, "edge_segments": 0}
        )
        row["recordings"] += 1
        row["segments"] += rec.n_segments
        row["edge_segments"] += rec.n_edge_segments
    return dict(sorted(out.items()))


def paper_split_spans_recordings(index: CacheIndex) -> dict[str, Any]:
    """Test whether the column-5 paper split mixes one recording across splits.

    ROADMAP 5.6 rule 4 / ADR-002 Section 3 require this to be *tested* before
    the paper split is used even for comparison. Returns the number of
    recordings whose segments carry more than one split value, and the
    per-recording value sets.
    """
    per_recording = {
        rec.recording_id: sorted(int(v) for v in np.unique(rec.paper_split))
        for rec in index.recordings
    }
    spanning = {k: v for k, v in per_recording.items() if len(v) > 1}
    return {
        "n_recordings": len(per_recording),
        "n_recordings_spanning_multiple_splits": len(spanning),
        "spanning_recording_ids": sorted(spanning),
        "values_per_recording": per_recording,
        "segments_per_split_value": {
            int(v): int(
                sum(
                    int(np.count_nonzero(rec.paper_split == v))
                    for rec in index.recordings
                )
            )
            for v in (1, 2, 3)
        },
    }


# --------------------------------------------------------------------------- #
# One-time conversion
# --------------------------------------------------------------------------- #


def _sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def _md5_file(path: Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.md5()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def _as_vector(value: Any, n: int, what: str) -> np.ndarray:
    arr = np.asarray(value).reshape(-1)
    if arr.size != n:
        raise ValueError(f"{what}: {arr.size} values, expected {n}")
    return arr


def build_cache(
    mat_path: str | Path,
    cache_dir: str | Path,
    *,
    verify_md5: bool = True,
    overwrite: bool = False,
    progress: Callable[[str], None] | None = None,
) -> CacheIndex:
    """Convert the `.mat` to a per-recording cache in **one** streaming pass.

    Writes `rec_000.npy .. rec_129.npy` (complex128, `(n_segments, 5, 256)`)
    and `index.json`. Peak memory is one 1 MiB inflate chunk plus the largest
    single recording, not the whole file. Idempotent: refuses to overwrite an
    existing index unless `overwrite=True`.
    """
    mat_path = Path(mat_path)
    cache_dir = Path(cache_dir)
    say = progress or (lambda _msg: None)

    if not mat_path.is_file():
        raise KthDataMissingError(
            f"KTH source file not found: {mat_path}. Download "
            f"{SOURCE_FILENAME} (1.5 GB, CC BY 4.0) from "
            "https://zenodo.org/records/5511912 into that directory; see "
            "docs/data_cards/kth_77ghz.md."
        )
    if _index_path(cache_dir).is_file() and not overwrite:
        raise FileExistsError(
            f"cache index already exists: {_index_path(cache_dir)} "
            "(pass overwrite=True to rebuild)"
        )

    size = mat_path.stat().st_size
    if size != SOURCE_BYTES:
        say(
            f"WARNING: {mat_path.name} is {size} bytes, pinned v1.0 is "
            f"{SOURCE_BYTES}; this may be a different version."
        )
    md5_ok = False
    if verify_md5:
        say("md5: hashing the source file ...")
        measured = _md5_file(mat_path)
        md5_ok = measured == SOURCE_MD5
        if not md5_ok:
            raise ValueError(
                f"md5 mismatch for {mat_path}: measured {measured}, "
                f"pinned v1.0 is {SOURCE_MD5}. Refusing to build a cache from "
                "an unverified file."
            )
        say(f"md5 verified: {measured}")

    cache_dir.mkdir(parents=True, exist_ok=True)

    labels: dict[int, str] = {}
    n_segments: dict[int, int] = {}
    sha: dict[int, str] = {}
    vectors: dict[str, dict[int, np.ndarray]] = {
        "range_m": {},
        "t_s": {},
        "paper_split": {},
        "edge_flag": {},
    }
    column_of_vector = {1: None, 2: "range_m", 3: "t_s", 4: "paper_split", 5: "edge_flag"}

    for k, value in iter_cell_array(mat_path, expected_dims=(KTH_N_RECORDINGS, 6)):
        row = k % KTH_N_RECORDINGS
        col = k // KTH_N_RECORDINGS
        if col == 0:
            if not isinstance(value, str):
                raise ValueError(f"cell ({row}, 0): expected a char label, got {type(value)}")
            label = label_for(value)
            labels[row] = label.raw_label
        elif col == 1:
            block = np.asarray(value)
            if block.ndim != 2 or block.shape[0] != SEGMENT_SAMPLES:
                raise ValueError(
                    f"cell ({row}, 1): shape {block.shape}, expected "
                    f"({SEGMENT_SAMPLES}, n_segments)"
                )
            if not np.iscomplexobj(block):
                raise ValueError(f"cell ({row}, 1): data is not complex")
            n = int(block.shape[1])
            # (1280, n) column-major -> (n, 5, 256) C-order: segment i is
            # contiguous, and row-block r of its 1280 samples is range cell r.
            out = np.ascontiguousarray(block.T).reshape(
                n, KTH_RANGE_CELLS, KTH_AZIMUTH_SAMPLES
            )
            path = cache_dir / _recording_filename(row)
            np.save(path, out)
            n_segments[row] = n
            sha[row] = _sha256_file(path)
            del block, out, value
            say(f"recording {row:3d} ({labels.get(row, '?'):>29s}): {n:5d} segments -> {path.name}")
        else:
            name = column_of_vector[col]
            assert name is not None
            vectors[name][row] = _as_vector(value, n_segments[row], f"cell ({row}, {col})")

    if sorted(labels) != list(range(KTH_N_RECORDINGS)):
        raise ValueError(
            f"expected {KTH_N_RECORDINGS} labelled recordings, got {len(labels)}"
        )

    recordings_json = []
    for row in range(KTH_N_RECORDINGS):
        label = label_for(labels[row])
        recordings_json.append(
            {
                "recording_id": row,
                "raw_label": label.raw_label,
                "group": label.group,
                "classifier_class": label.classifier_class,
                "mixed_species": label.mixed_species,
                "role": label.role,
                "n_segments": n_segments[row],
                "data_file": _recording_filename(row),
                "data_sha256": sha[row],
                "range_m": [float(v) for v in vectors["range_m"][row]],
                "t_s": [float(v) for v in vectors["t_s"][row]],
                "paper_split": [int(v) for v in vectors["paper_split"][row]],
                "edge_flag": [bool(v) for v in vectors["edge_flag"][row]],
            }
        )

    from datetime import datetime

    index_json = {
        "cache_version": CACHE_VERSION,
        "dataset_version": DATASET_VERSION,
        "source_filename": mat_path.name,
        "source_md5": SOURCE_MD5,
        "source_bytes": size,
        "source_md5_verified": md5_ok,
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "licence": "CC BY 4.0 - attribution required (Karlsson, Jansson, "
        "Hamalainen, RadarConf 2022); see docs/LICENSES.md",
        "recordings": recordings_json,
    }
    _index_path(cache_dir).write_text(
        json.dumps(index_json, indent=1), encoding="utf-8"
    )
    say(f"index written: {_index_path(cache_dir)}")
    return load_index(cache_dir)


def _main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(
        prog="python -m airews.data.kth",
        description="Build or inspect the per-recording KTH cache (T-6-10).",
    )
    parser.add_argument("command", choices=["build", "summary"])
    parser.add_argument(
        "--data-root", required=True, help="directory holding kth/<file>.mat"
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--no-md5", action="store_true", help="skip the md5 check")
    args = parser.parse_args(argv)

    data_root = Path(args.data_root)
    cache_dir = cache_dir_for(data_root)
    if args.command == "build":
        index = build_cache(
            mat_path_for(data_root),
            cache_dir,
            verify_md5=not args.no_md5,
            overwrite=args.overwrite,
            progress=print,
        )
    else:
        index = load_index(cache_dir)
    print(json.dumps({
        "cache_dir": str(index.cache_dir),
        "n_recordings": len(index.recordings),
        "n_segments": index.n_segments,
        "by_group": counts_by_group(index),
        "by_raw_label": counts_by_raw_label(index),
    }, indent=1))
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI
    raise SystemExit(_main())

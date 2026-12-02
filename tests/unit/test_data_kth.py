"""Tests for the KTH loader, label map and per-recording cache (T-6-10).

Two tiers:

- Dataset-free (the majority). The ADR-002 label map is a pure function and is
  tested exhaustively against the ADR table. The streaming MAT 5 reader and the
  whole cache round trip are tested against a *synthetic* 130x6 cell array
  written by `scipy.io.savemat`, so the end-to-end path runs in CI without the
  1.5 GB download.
- Real-data (skipped unless the local cache exists). These assert the measured
  numbers written into `docs/data_cards/kth_77ghz.md`, so the card and the code
  cannot drift apart silently.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import scipy.io as sio

from airews.data.kth import (
    CACHE_VERSION,
    DATASET_VERSION,
    RAW_LABEL_MAP,
    KthDataMissingError,
    KthUnknownLabelError,
    build_cache,
    cache_dir_for,
    counts_by_group,
    counts_by_raw_label,
    group_of_recording,
    iter_segments,
    label_for,
    load_index,
    mat_path_for,
    open_recording,
    paper_split_spans_recordings,
)
from airews.data.kth_matfile import MatFormatError, iter_cell_array, read_mat_header
from contracts.signal import KTH_AZIMUTH_SAMPLES, KTH_N_RECORDINGS, KTH_RANGE_CELLS

# --------------------------------------------------------------------------- #
# Label map (ADR-002 Section 2): pure function, no dataset needed
# --------------------------------------------------------------------------- #

#: The ADR-002 table transcribed independently of the implementation:
#: raw label -> (split group, classifier class, mixed_species, role).
ADR_002_TABLE = {
    "D1": ("drone", "drone", False, "classifier"),
    "D2": ("drone", "drone", False, "classifier"),
    "D3": ("drone", "drone", False, "classifier"),
    "D4": ("drone", "drone", False, "classifier"),
    "D5": ("drone", "drone", False, "classifier"),
    "D6": ("drone", "drone", False, "classifier"),
    "seagull": ("bird", "bird", False, "classifier"),
    "black-headed gull": ("bird", "bird", False, "classifier"),
    "pigeon": ("bird", "bird", False, "classifier"),
    "raven": ("bird", "bird", False, "classifier"),
    "heron": ("bird", "bird", False, "classifier"),
    "seagull and black-headed gull": ("bird", "bird", True, "classifier"),
    "human_walk": ("human", None, False, "ood"),
    "human_run": ("human", None, False, "ood"),
    "CR": ("reflector", None, False, "calibration"),
}


@pytest.mark.parametrize("raw", sorted(ADR_002_TABLE))
def test_label_map_matches_adr_002(raw: str) -> None:
    group, classifier_class, mixed, role = ADR_002_TABLE[raw]
    label = label_for(raw)
    assert label.raw_label == raw
    assert label.group == group
    assert label.classifier_class == classifier_class
    assert label.mixed_species is mixed
    assert label.role == role


def test_label_map_covers_exactly_the_15_raw_labels() -> None:
    assert set(RAW_LABEL_MAP) == set(ADR_002_TABLE)
    assert len(RAW_LABEL_MAP) == 15


def test_only_the_gull_mixture_is_flagged_mixed_species() -> None:
    flagged = {k for k, v in RAW_LABEL_MAP.items() if v.mixed_species}
    assert flagged == {"seagull and black-headed gull"}


def test_humans_and_reflector_are_not_classifier_classes() -> None:
    # ADR-002 2b/2c: never a class; ProjectClass is drone|bird only.
    for raw in ("human_walk", "human_run", "CR"):
        assert label_for(raw).classifier_class is None
    for raw, label in RAW_LABEL_MAP.items():
        assert label.classifier_class in (None, "drone", "bird"), raw


def test_label_map_tolerates_padding_and_case_but_never_guesses() -> None:
    assert label_for("  D1 ").group == "drone"
    assert label_for("SEAGULL").classifier_class == "bird"
    assert label_for("seagull  and   black-headed gull").mixed_species is True
    with pytest.raises(KthUnknownLabelError):
        label_for("D7")
    with pytest.raises(KthUnknownLabelError):
        label_for("")


# --------------------------------------------------------------------------- #
# Synthetic .mat fixture: the real file's layout in miniature
# --------------------------------------------------------------------------- #

#: One entry per synthetic recording, in the real file's **recording-level**
#: proportions (MEASURED_RECORDINGS_PER_RAW_LABEL below, measured from the
#: pinned v1.0 file), so the fixture exercises the same class imbalance the
#: split generator has to cope with: 1 pigeon and 1 raven recording, 34 seagull
#: recordings, 19 corner-reflector recordings that never enter a split.
_SYNTH_LABELS = (
    ["D1"] * 8
    + ["D2"] * 9
    + ["D3"] * 4
    + ["D4"] * 4
    + ["D5"] * 4
    + ["D6"] * 15
    + ["human_walk"] * 7
    + ["human_run"] * 4
    + ["seagull"] * 34
    + ["black-headed gull"] * 11
    + ["pigeon", "raven"]
    + ["heron"] * 5
    + ["seagull and black-headed gull"] * 4
    + ["CR"] * 19
)
assert len(_SYNTH_LABELS) == KTH_N_RECORDINGS


def _make_synthetic_mat(
    path: Path, *, compress: bool, n_segments: int = 3
) -> dict[int, np.ndarray]:
    """Write a 130x6 cell array with the real column layout. Returns the blocks."""
    rng = np.random.default_rng(20261202)
    cells = np.empty((KTH_N_RECORDINGS, 6), dtype=object)
    blocks: dict[int, np.ndarray] = {}
    for row, raw_label in enumerate(_SYNTH_LABELS):
        n = n_segments + (row % 2)
        block = (
            rng.standard_normal((KTH_RANGE_CELLS * KTH_AZIMUTH_SAMPLES, n))
            + 1j * rng.standard_normal((KTH_RANGE_CELLS * KTH_AZIMUTH_SAMPLES, n))
        )
        blocks[row] = block
        cells[row, 0] = raw_label
        cells[row, 1] = block
        cells[row, 2] = (10.0 + np.arange(n, dtype=np.float64)).reshape(n, 1)
        cells[row, 3] = (0.1 * np.arange(n, dtype=np.float64)).reshape(n, 1)
        cells[row, 4] = np.array([1, 2, 3] * n, dtype=np.uint8)[:n].reshape(n, 1)
        edge = np.zeros((n, 1), dtype=bool)
        if row == 5:
            edge[0] = True
        cells[row, 5] = edge
    sio.savemat(path, {"data": cells}, do_compression=compress)
    return blocks


@pytest.fixture(params=[False, True], ids=["uncompressed", "compressed"])
def synthetic_mat(request, tmp_path: Path) -> tuple[Path, dict[int, np.ndarray]]:
    path = tmp_path / "synthetic_kth.mat"
    blocks = _make_synthetic_mat(path, compress=request.param)
    return path, blocks


# --------------------------------------------------------------------------- #
# Streaming MAT 5 reader
# --------------------------------------------------------------------------- #


def test_read_mat_header_is_cheap_and_reports_compression(
    synthetic_mat: tuple[Path, dict[int, np.ndarray]],
) -> None:
    path, _ = synthetic_mat
    header = read_mat_header(path)
    assert header["endian"] == "IM"
    assert "MATLAB 5.0 MAT-file" in header["text"]
    assert header["first_element_type"] in (14, 15)
    assert header["first_element_compressed"] == (header["first_element_type"] == 15)


def test_streaming_reader_reproduces_every_cell(
    synthetic_mat: tuple[Path, dict[int, np.ndarray]],
) -> None:
    path, blocks = synthetic_mat
    seen: dict[int, object] = dict(iter_cell_array(path, expected_dims=(130, 6)))
    assert len(seen) == KTH_N_RECORDINGS * 6
    for row, raw_label in enumerate(_SYNTH_LABELS):
        # column-major: linear index k is (row k % 130, column k // 130)
        assert seen[row] == raw_label
        np.testing.assert_array_equal(
            seen[row + KTH_N_RECORDINGS], blocks[row]
        )
        assert seen[row + KTH_N_RECORDINGS].dtype == np.complex128
        assert seen[row + 5 * KTH_N_RECORDINGS].dtype == bool


def test_streaming_reader_can_skip_cells(
    synthetic_mat: tuple[Path, dict[int, np.ndarray]],
) -> None:
    path, _ = synthetic_mat
    wanted = {0, 7, 129}
    seen = dict(iter_cell_array(path, want=lambda k: k in wanted))
    assert set(seen) == wanted
    assert seen[0] == _SYNTH_LABELS[0]


def test_streaming_reader_matches_scipy_cell_order(
    synthetic_mat: tuple[Path, dict[int, np.ndarray]],
) -> None:
    """Our column-major assumption is scipy's, checked element by element."""
    path, _ = synthetic_mat
    reference = sio.loadmat(path)["data"]
    streamed = dict(iter_cell_array(path))
    for k, value in streamed.items():
        row, col = k % KTH_N_RECORDINGS, k // KTH_N_RECORDINGS
        ref = reference[row, col]
        if isinstance(value, str):
            assert value == str(np.asarray(ref).ravel()[0]).strip()
        else:
            np.testing.assert_array_equal(
                np.asarray(value).reshape(-1), np.asarray(ref).reshape(-1)
            )


def test_streaming_reader_rejects_wrong_dims(
    synthetic_mat: tuple[Path, dict[int, np.ndarray]],
) -> None:
    path, _ = synthetic_mat
    with pytest.raises(MatFormatError, match="dimensions"):
        list(iter_cell_array(path, expected_dims=(2, 2)))


def test_streaming_reader_rejects_a_struct_variable(tmp_path: Path) -> None:
    path = tmp_path / "struct.mat"
    sio.savemat(path, {"data": {"a": np.zeros(3)}})
    with pytest.raises(MatFormatError):
        list(iter_cell_array(path))


def test_streaming_reader_raises_on_truncation(
    synthetic_mat: tuple[Path, dict[int, np.ndarray]],
) -> None:
    path, _ = synthetic_mat
    cut = path.with_name("cut.mat")
    cut.write_bytes(path.read_bytes()[: path.stat().st_size // 2])
    with pytest.raises(MatFormatError):
        list(iter_cell_array(cut))


def test_streaming_reader_names_a_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="nope.mat"):
        list(iter_cell_array(tmp_path / "nope.mat"))


# --------------------------------------------------------------------------- #
# Cache build and read, end to end, without the real dataset
# --------------------------------------------------------------------------- #


@pytest.fixture
def synthetic_cache(tmp_path: Path) -> tuple[Path, dict[int, np.ndarray]]:
    data_root = tmp_path / "data"
    (data_root / "kth").mkdir(parents=True)
    blocks = _make_synthetic_mat(mat_path_for(data_root), compress=True)
    build_cache(
        mat_path_for(data_root), cache_dir_for(data_root), verify_md5=False
    )
    return data_root, blocks


def test_build_cache_writes_one_file_per_recording(
    synthetic_cache: tuple[Path, dict[int, np.ndarray]],
) -> None:
    data_root, _ = synthetic_cache
    cache = cache_dir_for(data_root)
    assert sorted(p.name for p in cache.glob("*.npy")) == [
        f"rec_{i:03d}.npy" for i in range(KTH_N_RECORDINGS)
    ]
    index = load_index(cache)
    assert index.cache_version == CACHE_VERSION
    assert len(index.recordings) == KTH_N_RECORDINGS
    assert index.source_md5_verified is False  # verify_md5=False was used
    assert [r.recording_id for r in index.recordings] == list(range(KTH_N_RECORDINGS))


def test_cached_samples_are_bit_identical_to_the_mat(
    synthetic_cache: tuple[Path, dict[int, np.ndarray]],
) -> None:
    data_root, blocks = synthetic_cache
    cache = cache_dir_for(data_root)
    index = load_index(cache)
    for rid in (0, 5, 67, 129):
        samples, meta = open_recording(rid, cache, index=index)
        assert samples.shape == (
            meta.n_segments,
            KTH_RANGE_CELLS,
            KTH_AZIMUTH_SAMPLES,
        )
        for j in range(meta.n_segments):
            np.testing.assert_array_equal(
                np.asarray(samples[j]),
                blocks[rid][:, j].reshape(KTH_RANGE_CELLS, KTH_AZIMUTH_SAMPLES),
            )


def test_open_recording_is_memory_mapped_by_default(
    synthetic_cache: tuple[Path, dict[int, np.ndarray]],
) -> None:
    data_root, _ = synthetic_cache
    samples, _ = open_recording(0, cache_dir_for(data_root))
    assert isinstance(samples, np.memmap)


def test_iter_segments_fills_every_rawsegment_field(
    synthetic_cache: tuple[Path, dict[int, np.ndarray]],
) -> None:
    data_root, blocks = synthetic_cache
    segments = list(iter_segments(5, cache_dir_for(data_root)))
    assert [s.segment_idx for s in segments] == list(range(len(segments)))
    first = segments[0]
    assert first.recording_id == 5
    assert first.raw_label == _SYNTH_LABELS[5] == "D1"
    assert first.mixed_species is False
    assert first.dataset_version == DATASET_VERSION
    assert first.data.shape == (KTH_RANGE_CELLS, KTH_AZIMUTH_SAMPLES)
    assert np.iscomplexobj(first.data)
    assert first.edge_flag is True  # row 5 segment 0 was flagged in the fixture
    assert first.paper_split in (1, 2, 3)
    assert first.range_m == pytest.approx(10.0)
    assert first.t_s == pytest.approx(0.0)
    np.testing.assert_array_equal(
        first.data, blocks[5][:, 0].reshape(KTH_RANGE_CELLS, KTH_AZIMUTH_SAMPLES)
    )


def test_iter_segments_can_exclude_edge_flagged_segments(
    synthetic_cache: tuple[Path, dict[int, np.ndarray]],
) -> None:
    data_root, _ = synthetic_cache
    cache = cache_dir_for(data_root)
    allseg = list(iter_segments(5, cache))
    kept = list(iter_segments(5, cache, include_edge=False))
    assert len(kept) == len(allseg) - 1
    assert all(not s.edge_flag for s in kept)
    # the dropped segment keeps its original index, it is not renumbered
    assert [s.segment_idx for s in kept] == list(range(1, len(allseg)))


def test_mixed_species_flag_reaches_rawsegment(
    synthetic_cache: tuple[Path, dict[int, np.ndarray]],
) -> None:
    data_root, _ = synthetic_cache
    rid = _SYNTH_LABELS.index("seagull and black-headed gull")
    segments = list(iter_segments(rid, cache_dir_for(data_root)))
    assert segments and all(s.mixed_species for s in segments)
    assert all(s.raw_label == "seagull and black-headed gull" for s in segments)


def test_group_of_recording_feeds_the_split_generator(
    synthetic_cache: tuple[Path, dict[int, np.ndarray]],
) -> None:
    from airews.eval.splits import split_kth_recordings

    data_root, _ = synthetic_cache
    index = load_index(cache_dir_for(data_root))
    groups = group_of_recording(index)
    assert set(groups) == set(range(KTH_N_RECORDINGS))
    assert set(groups.values()) == {"drone", "bird", "human", "reflector"}
    # ADR-002 Section 3: human and CR recordings stay out of train/val/test.
    trainable = [r for r, g in groups.items() if g in ("drone", "bird")]
    result = split_kth_recordings(
        trainable, np.random.default_rng(0), {r: groups[r] for r in trainable}
    )
    assigned = [rid for ids in result.splits.values() for rid in ids]
    assert sorted(assigned) == sorted(trainable)


def test_counts_are_consistent_with_the_index(
    synthetic_cache: tuple[Path, dict[int, np.ndarray]],
) -> None:
    data_root, _ = synthetic_cache
    index = load_index(cache_dir_for(data_root))
    by_label = counts_by_raw_label(index)
    by_group = counts_by_group(index)
    assert sum(v["recordings"] for v in by_label.values()) == KTH_N_RECORDINGS
    assert sum(v["segments"] for v in by_label.values()) == index.n_segments
    assert sum(v["segments"] for v in by_group.values()) == index.n_segments
    assert by_group["drone"]["recordings"] == sum(
        1 for lab in _SYNTH_LABELS if lab.startswith("D")
    )


def test_paper_split_report_runs_on_the_index(
    synthetic_cache: tuple[Path, dict[int, np.ndarray]],
) -> None:
    data_root, _ = synthetic_cache
    report = paper_split_spans_recordings(load_index(cache_dir_for(data_root)))
    assert report["n_recordings"] == KTH_N_RECORDINGS
    # the fixture deliberately mixes split values inside a recording
    assert report["n_recordings_spanning_multiple_splits"] > 0


def test_build_cache_refuses_to_overwrite_and_then_allows_it(
    synthetic_cache: tuple[Path, dict[int, np.ndarray]],
) -> None:
    data_root, _ = synthetic_cache
    with pytest.raises(FileExistsError):
        build_cache(
            mat_path_for(data_root), cache_dir_for(data_root), verify_md5=False
        )
    build_cache(
        mat_path_for(data_root),
        cache_dir_for(data_root),
        verify_md5=False,
        overwrite=True,
    )


def test_build_cache_refuses_a_file_with_the_wrong_md5(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    (data_root / "kth").mkdir(parents=True)
    _make_synthetic_mat(mat_path_for(data_root), compress=True)
    with pytest.raises(ValueError, match="md5 mismatch"):
        build_cache(mat_path_for(data_root), cache_dir_for(data_root))


def test_missing_source_and_missing_cache_name_the_path(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    (data_root / "kth").mkdir(parents=True)
    with pytest.raises(KthDataMissingError, match="data_SAAB_SIRS_77GHz_FMCW.mat"):
        build_cache(mat_path_for(data_root), cache_dir_for(data_root))
    with pytest.raises(KthDataMissingError, match="index.json"):
        load_index(cache_dir_for(data_root))


def test_stale_cache_version_is_refused(
    synthetic_cache: tuple[Path, dict[int, np.ndarray]],
) -> None:
    data_root, _ = synthetic_cache
    index_path = cache_dir_for(data_root) / "index.json"
    raw = json.loads(index_path.read_text(encoding="utf-8"))
    raw["cache_version"] = "v0"
    index_path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(KthDataMissingError, match="rebuild"):
        load_index(cache_dir_for(data_root))


def test_index_rejects_inconsistent_vector_lengths(
    synthetic_cache: tuple[Path, dict[int, np.ndarray]],
) -> None:
    data_root, _ = synthetic_cache
    index_path = cache_dir_for(data_root) / "index.json"
    raw = json.loads(index_path.read_text(encoding="utf-8"))
    raw["recordings"][0]["t_s"] = raw["recordings"][0]["t_s"][:-1]
    index_path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="t_s"):
        load_index(cache_dir_for(data_root))


# --------------------------------------------------------------------------- #
# Real data: skipped unless the local cache has been built
# --------------------------------------------------------------------------- #


def _real_cache() -> Path | None:
    from airews.data.kth import resolve_data_root

    try:
        root = resolve_data_root()
    except KthDataMissingError:
        return None
    cache = cache_dir_for(root)
    return cache if (cache / "index.json").is_file() else None


needs_real_cache = pytest.mark.skipif(
    _real_cache() is None,
    reason="KTH per-recording cache not built locally (see docs/data_cards/kth_77ghz.md)",
)

#: Measured in T-6-10 from the pinned v1.0 file and written into the data card.
#: If the cache is rebuilt from a different file these fail, which is the point.
MEASURED_SEGMENTS_PER_RAW_LABEL = {
    "CR": 3280,
    "D1": 6921,
    "D2": 9555,
    "D3": 10212,
    "D4": 8735,
    "D5": 12093,
    "D6": 11252,
    "black-headed gull": 4364,
    "heron": 387,
    "human_run": 1499,
    "human_walk": 4529,
    "pigeon": 32,
    "raven": 19,
    "seagull": 2550,
    "seagull and black-headed gull": 440,
}
MEASURED_RECORDINGS_PER_RAW_LABEL = {
    "CR": 19, "D1": 8, "D2": 9, "D3": 4, "D4": 4, "D5": 4, "D6": 15,
    "black-headed gull": 11, "heron": 5, "human_run": 4, "human_walk": 7,
    "pigeon": 1, "raven": 1, "seagull": 34,
    "seagull and black-headed gull": 4,
}


@needs_real_cache
def test_real_cache_reproduces_the_data_card_counts() -> None:
    cache = _real_cache()
    assert cache is not None
    index = load_index(cache)
    assert index.source_md5_verified is True
    assert len(index.recordings) == KTH_N_RECORDINGS
    assert index.n_segments == 75_868
    by_label = counts_by_raw_label(index)
    assert {k: v["segments"] for k, v in by_label.items()} == (
        MEASURED_SEGMENTS_PER_RAW_LABEL
    )
    assert {k: v["recordings"] for k, v in by_label.items()} == (
        MEASURED_RECORDINGS_PER_RAW_LABEL
    )
    assert sum(r.n_edge_segments for r in index.recordings) == 67


@needs_real_cache
def test_real_cache_group_totals() -> None:
    cache = _real_cache()
    assert cache is not None
    by_group = counts_by_group(load_index(cache))
    assert {k: v["segments"] for k, v in by_group.items()} == {
        "drone": 58_768,
        "bird": 7_792,
        "human": 6_028,
        "reflector": 3_280,
    }
    assert {k: v["recordings"] for k, v in by_group.items()} == {
        "drone": 44,
        "bird": 56,
        "human": 11,
        "reflector": 19,
    }


@needs_real_cache
def test_real_paper_split_mixes_every_recording_so_it_is_never_our_split() -> None:
    """ROADMAP 5.6 rule 4 / ADR-002 Section 3: test it, then report it."""
    cache = _real_cache()
    assert cache is not None
    report = paper_split_spans_recordings(load_index(cache))
    assert report["n_recordings_spanning_multiple_splits"] == 130
    assert report["segments_per_split_value"] == {1: 57_868, 2: 9_000, 3: 9_000}


@needs_real_cache
def test_real_recording_loads_without_reading_the_whole_mat() -> None:
    cache = _real_cache()
    assert cache is not None
    index = load_index(cache)
    samples, meta = open_recording(67, cache, index=index)  # pigeon, 32 segments
    assert isinstance(samples, np.memmap)
    assert meta.raw_label == "pigeon"
    assert meta.n_segments == 32
    segments = list(iter_segments(67, cache, index=index))
    assert len(segments) == 32
    assert all(s.data.shape == (KTH_RANGE_CELLS, KTH_AZIMUTH_SAMPLES) for s in segments)
    assert all(s.dataset_version == DATASET_VERSION for s in segments)


@needs_real_cache
def test_real_centre_range_cell_dominates_under_the_block_reshape() -> None:
    """The [A] reshape assumption, as an executable check.

    The dataset is target-centred on range index 2 (0-based; the record page
    calls it "the third range cell"). Under `reshape(5, 256)` the mean power
    must peak there; under the interleaved alternative the five cells are
    statistically indistinguishable, which is how we know the layout.
    """
    cache = _real_cache()
    assert cache is not None
    index = load_index(cache)
    samples, meta = open_recording(0, cache, index=index)
    sub = np.asarray(samples[: min(200, meta.n_segments)])
    power = (np.abs(sub) ** 2).mean(axis=(0, 2))
    assert int(np.argmax(power)) == 2
    # outer cells are far below the centre (measured: about -18 dB on rec 0)
    assert power[0] < 0.1 * power[2]
    assert power[4] < 0.1 * power[2]

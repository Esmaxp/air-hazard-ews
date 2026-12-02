"""Unit tests for the KTH image table and the gated CNN stretch (T-6-13).

Dataset-free: the image tables are synthetic. The CNN tests are skipped when
torch is absent, because the handcrafted baseline - the actual deliverable -
needs no torch and must stay testable without it.
"""

from __future__ import annotations

import numpy as np
import pytest

from airews.classify import kth_baseline as kb
from airews.classify.kth_features import KthFeatureError
from airews.classify.kth_images import ImageTable, extract_image_split, load_image_table

torch = pytest.importorskip("torch", reason="CNN stretch needs torch")

from airews.classify import kth_cnn as kc  # noqa: E402

IMAGE_SHAPE = (64, 11)


def make_images(
    spec: list[tuple[int, int, int]],
    *,
    rng: np.random.Generator | None = None,
    separable: bool = True,
) -> ImageTable:
    """`spec` is `(recording_id, class, n_images)`; drones get a bright row."""
    rng = rng or np.random.default_rng(0)
    xs, ys, rids, sidx, raws = [], [], [], [], []
    for rid, cls, n in spec:
        x = rng.normal(0.0, 1.0, (n, *IMAGE_SHAPE)).astype(np.float32)
        if separable:
            # a bright horizontal line at a class-dependent Doppler row
            x[:, 20 + 20 * cls, :] += 12.0
        xs.append(x)
        ys.append(np.full(n, cls, dtype=np.int8))
        rids.append(np.full(n, rid, dtype=np.int32))
        sidx.append(np.arange(n, dtype=np.int32))
        raws.append(np.array(["D1" if cls else "seagull"] * n, dtype=object))
    return ImageTable(
        x=np.concatenate(xs),
        y=np.concatenate(ys),
        recording_id=np.concatenate(rids),
        segment_idx=np.concatenate(sidx),
        raw_label=np.concatenate(raws),
    )


# --------------------------------------------------------------------------- #
# ImageTable
# --------------------------------------------------------------------------- #


def test_image_table_rejects_a_two_dimensional_x() -> None:
    with pytest.raises(ValueError, match="doppler, time"):
        ImageTable(
            x=np.zeros((3, 64), dtype=np.float32),
            y=np.zeros(3, dtype=np.int8),
            recording_id=np.zeros(3, dtype=np.int32),
            segment_idx=np.arange(3, dtype=np.int32),
            raw_label=np.array(["D1"] * 3, dtype=object),
        )


def test_image_table_rejects_non_finite_pixels() -> None:
    t = make_images([(1, 1, 3)])
    x = t.x.copy()
    x[0, 0, 0] = np.inf
    with pytest.raises(ValueError, match="NaN or Inf"):
        ImageTable(
            x=x,
            y=t.y,
            recording_id=t.recording_id,
            segment_idx=t.segment_idx,
            raw_label=t.raw_label,
        )


def test_image_table_round_trips(tmp_path) -> None:
    t = make_images([(1, 1, 4), (2, 0, 3)])
    t.meta["split"] = "train"
    back = load_image_table(t.save(tmp_path / "img.npz"))
    assert np.allclose(back.x, t.x)
    assert np.array_equal(back.y, t.y)
    assert back.recordings == (1, 2)
    assert back.meta["split"] == "train"


def test_image_subsample_matches_the_feature_cap_rule() -> None:
    """Both arms must see the same segments, so the stride must be identical."""
    from airews.classify.kth_features import FEATURE_NAMES, FeatureTable, subsample_per_recording

    img = make_images([(1, 1, 500), (2, 0, 30)])
    feat = FeatureTable(
        x=np.zeros((530, len(FEATURE_NAMES))),
        y=img.y,
        recording_id=img.recording_id,
        segment_idx=img.segment_idx,
        raw_label=img.raw_label,
        mixed_species=np.zeros(530, dtype=bool),
    )
    a = img.subsample_per_recording(100)
    b = subsample_per_recording(feat, 100)
    assert np.array_equal(a.segment_idx, b.segment_idx)
    assert np.array_equal(a.recording_id, b.recording_id)


def test_image_extraction_refuses_the_test_split() -> None:
    with pytest.raises(KthFeatureError, match="rule 11"):
        extract_image_split("test")


# --------------------------------------------------------------------------- #
# The CNN
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("pooling", ["global_avg", "time_avg_keep_doppler"])
def test_the_cnn_is_small_on_purpose(pooling: str) -> None:
    model = kc.build_model(kc.CnnConfig(pooling=pooling))
    n = sum(p.numel() for p in model.parameters())
    assert n < 20_000, f"{n} parameters: the stretch is meant to stay small"


def test_pooling_leaves_the_time_axis_intact() -> None:
    """11 time frames must survive: two time-pooling steps would leave 2."""
    model = kc.build_model(kc.CnnConfig())
    model.eval()
    with torch.no_grad():
        out = model.features(torch.zeros(1, 1, 64, 11))
    assert out.shape[-1] == 11
    assert out.shape[-2] == 16  # 64 -> 32 -> 16 along Doppler


def test_training_is_reproducible_from_the_seed() -> None:
    train = make_images([(r, r % 2, 40) for r in range(1, 9)])
    val = make_images([(r, r % 2, 20) for r in range(100, 104)])
    cfg = kc.CnnConfig(seed=5, epochs=2, batch_size=32)
    a = kc.predict_drone_proba(kc.train_cnn(train, val, cfg, verbose=False), val)
    b = kc.predict_drone_proba(kc.train_cnn(train, val, cfg, verbose=False), val)
    assert np.allclose(a, b)


def test_a_different_seed_gives_a_different_model() -> None:
    train = make_images([(r, r % 2, 40) for r in range(1, 9)])
    val = make_images([(r, r % 2, 20) for r in range(100, 104)])
    a = kc.predict_drone_proba(
        kc.train_cnn(train, val, kc.CnnConfig(seed=5, epochs=2, batch_size=32), verbose=False),
        val,
    )
    c = kc.predict_drone_proba(
        kc.train_cnn(train, val, kc.CnnConfig(seed=6, epochs=2, batch_size=32), verbose=False),
        val,
    )
    assert not np.allclose(a, c)


def test_training_never_touches_the_numpy_global_rng() -> None:
    """CLAUDE.md rule 5; the planted-bug drill enforces it on main."""
    train = make_images([(r, r % 2, 30) for r in range(1, 7)])
    val = make_images([(r, r % 2, 15) for r in range(100, 104)])
    before = np.random.get_state()[1][:5].copy()  # noqa: NPY002
    kc.train_cnn(train, val, kc.CnnConfig(seed=1, epochs=1, batch_size=32), verbose=False)
    after = np.random.get_state()[1][:5]  # noqa: NPY002
    assert np.array_equal(before, after)


def test_the_cnn_module_never_calls_np_random_seed() -> None:
    """Parsed, not grepped: the docstring *discusses* np.random.seed."""
    import ast
    from pathlib import Path

    tree = ast.parse(Path(kc.__file__).read_text(encoding="utf-8"))
    offenders = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        fn = node.func
        if isinstance(fn, ast.Attribute) and fn.attr == "seed":
            parts = []
            cur: ast.AST = fn
            while isinstance(cur, ast.Attribute):
                parts.append(cur.attr)
                cur = cur.value
            if isinstance(cur, ast.Name):
                parts.append(cur.id)
            dotted = ".".join(reversed(parts))
            if dotted in {"np.random.seed", "numpy.random.seed", "random.seed"}:
                offenders.append((dotted, node.lineno))
    assert offenders == [], f"global seeding calls: {offenders}"


def test_standardisation_uses_train_statistics_only() -> None:
    train = make_images([(r, r % 2, 30) for r in range(1, 7)])
    val = make_images([(r, r % 2, 15) for r in range(100, 104)])
    val_shifted = ImageTable(
        x=val.x + 1000.0,
        y=val.y,
        recording_id=val.recording_id,
        segment_idx=val.segment_idx,
        raw_label=val.raw_label,
    )
    run = kc.train_cnn(train, val, kc.CnnConfig(seed=2, epochs=1, batch_size=32), verbose=False)
    # The stored statistics come from train, so a shifted validation set is
    # *not* re-centred: the predictions must change.
    a = kc.predict_drone_proba(run, val)
    b = kc.predict_drone_proba(run, val_shifted)
    assert not np.allclose(a, b)
    assert run.mean == pytest.approx(float(train.subsample_per_recording(200).x.mean()))


def test_global_average_pooling_cannot_see_doppler_position() -> None:
    """The design flaw, pinned: `make_images` separates the classes only by the
    Doppler **row** of an otherwise identical bright line, and a head that
    averages over both axes cannot represent that. The handcrafted arm's third
    most important feature is `doppler_centroid_hz`, so this handicapped the
    CNN arm; `time_avg_keep_doppler` is the same-size fix, tested below.
    """
    train = make_images([(r, r % 2, 60) for r in range(1, 13)], separable=True)
    val = make_images([(r, r % 2, 30) for r in range(100, 108)], separable=True)
    run = kc.train_cnn(
        train, val, kc.CnnConfig(seed=3, epochs=6, batch_size=32), verbose=False
    )
    p = kc.predict_drone_proba(run, val)
    m = kb.segment_metrics(val.y, (p >= 0.5).astype(np.int8))
    assert m["macro_f1"] < 0.8, (
        "global_avg unexpectedly learned a position-only signal; if the head "
        "changed, this test and the report's Section 12.7 need revisiting"
    )


def test_keeping_the_doppler_axis_learns_a_position_only_signal() -> None:
    train = make_images([(r, r % 2, 60) for r in range(1, 13)], separable=True)
    val = make_images([(r, r % 2, 30) for r in range(100, 108)], separable=True)
    run = kc.train_cnn(
        train,
        val,
        kc.CnnConfig(
            seed=3, epochs=6, batch_size=32, pooling="time_avg_keep_doppler"
        ),
        verbose=False,
    )
    p = kc.predict_drone_proba(run, val)
    m = kb.segment_metrics(val.y, (p >= 0.5).astype(np.int8))
    assert m["macro_f1"] > 0.9


def test_an_unknown_pooling_mode_raises() -> None:
    with pytest.raises(ValueError, match="unknown pooling"):
        kc.build_model(kc.CnnConfig(pooling="attention"))


def test_evaluate_cnn_uses_the_baselines_metric_code() -> None:
    train = make_images([(r, r % 2, 40) for r in range(1, 9)])
    val = make_images([(r, r % 2, 20) for r in range(100, 106)])
    run = kc.train_cnn(train, val, kc.CnnConfig(seed=4, epochs=2, batch_size=32), verbose=False)
    ev = kc.evaluate_cnn("cnn", run, val, np.random.default_rng(0), n_resamples=100)
    assert ev["segment"]["n"] == len(val)
    assert ev["recording_mean_proba"]["n"] == len(val.recordings)
    assert ev["confidence_intervals"]["segment_macro_f1"]["resample_unit"] == "recording"
    assert ev["n_parameters"] < 20_000
    # the proxy table must not change the metric: recompute by hand
    p = kc.predict_drone_proba(run, val)
    direct = kb.segment_metrics(val.y, (p >= 0.5).astype(np.int8))
    assert ev["segment"]["macro_f1"] == pytest.approx(direct["macro_f1"])


def test_image_label_shuffle_is_at_recording_level() -> None:
    t = make_images([(r, r % 2, 20) for r in range(1, 11)])
    s = kc.shuffle_image_labels(t, np.random.default_rng(9))
    assert len(s.label_of_recording()) == 10
    assert sum(s.label_of_recording().values()) == sum(t.label_of_recording().values())
    assert s.meta["label_shuffle"]["unit"] == "recording"
    assert s.meta["label_shuffle"]["n_recordings_relabelled"] > 0


def test_image_label_shuffle_destroys_the_signal() -> None:
    train = make_images([(r, r % 2, 40) for r in range(1, 13)], separable=True)
    val = make_images([(r, r % 2, 30) for r in range(100, 108)], separable=True)
    shuffled = kc.shuffle_image_labels(train, np.random.default_rng(2))
    run = kc.train_cnn(shuffled, val, kc.CnnConfig(seed=3, epochs=4, batch_size=32), verbose=False)
    p = kc.predict_drone_proba(run, val)
    m = kb.segment_metrics(val.y, (p >= 0.5).astype(np.int8))
    assert m["balanced_accuracy"] < 0.75


def test_the_proba_adapter_refuses_a_length_mismatch() -> None:
    adapter = kc._ProbaModel(np.array([0.1, 0.9]))
    with pytest.raises(ValueError, match="cached probabilities"):
        adapter.predict_proba(np.zeros((3, 15)))

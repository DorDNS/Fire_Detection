import pytest

from src.models.detection.prepare_dataset import assign_groups, clean_label_lines


def test_clean_label_lines_drops_invalid_rows():
    rows = ["0 0.5 0.5 0.2 0.2", "1 0.5 0.5 0.0 0.0", "2 0.5 0.5 0.1 0.1", "0 1.5 0.5 0.1 0.1", "bad row", ""]
    kept, dropped = clean_label_lines(rows)
    assert kept == ["0 0.5 0.5 0.2 0.2"] and dropped == 4


def test_assign_groups_respects_fractions_and_is_deterministic():
    sizes = [60, 50, 40, 30, 20] + [1] * 400
    f = {"train": 0.8, "val": 0.1, "test": 0.1}
    a = assign_groups(sizes, f, seed=1)
    assert a == assign_groups(sizes, f, seed=1)
    total = sum(sizes)
    for s, frac in f.items():
        got = sum(sz for sz, x in zip(sizes, a) if x == s) / total
        assert got == pytest.approx(frac, abs=0.05)


def test_estimate_total_seconds():
    from src.models.detection.train import estimate_total_seconds

    # 500 images in 100 s on 17,000 train images, 60 s validation, 10 epochs
    assert estimate_total_seconds(100.0, 500, 17000, 60.0, 10) == pytest.approx((100 / 500 * 17000 + 60) * 10)

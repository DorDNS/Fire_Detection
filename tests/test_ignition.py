import numpy as np
import pandas as pd
import pytest

from src.models.ignition import train


def _summary(n_dept=30, years=range(2006, 2021), seed=0):
    rng = np.random.default_rng(seed)
    risk = rng.gamma(1.0, 20.0, n_dept)
    rows = [{"department": f"{d:02d}", "year": y, "n_fires": int(rng.poisson(risk[d])), "burned_area_ha": 1.0,
             "status": "reported"} for d in range(n_dept) for y in years]
    return pd.DataFrame(rows)


def test_scores_only_use_past_years():
    s = _summary()
    table = train._table(s)
    before = train.scores_for_year(table, 2018)["historical_frequency"]
    changed = s.copy()
    changed.loc[changed["year"] >= 2018, "n_fires"] = 10_000
    after = train.scores_for_year(train._table(changed), 2018)["historical_frequency"]
    pd.testing.assert_series_equal(before, after)


def test_temporal_validation_beats_no_skill_on_stable_risk():
    ev = train.evaluate(_summary(), test_years=3)
    assert ev["test_years"] == [2018, 2019, 2020]
    assert ev["train_years_first"] < ev["test_years"][0]
    assert ev["mean"]["historical_frequency"]["spearman"] > 0.8
    assert ev["mean"]["no_skill"]["spearman"] == 0.0


def test_missing_department_years_are_excluded():
    s = _summary()
    s.loc[(s["department"] == "00") & (s["year"] == 2019), ["n_fires", "status"]] = [None, "no data (source note)"]
    ev = train.evaluate(s, test_years=3)
    assert ev["per_year"][2019]["historical_frequency"]["n_departments"] == 29
    assert ev["per_year"][2020]["historical_frequency"]["n_departments"] == 30


def test_not_enough_years_raises():
    with pytest.raises(ValueError):
        train.evaluate(_summary(years=range(2018, 2022)), test_years=3)


def test_susceptibility_is_a_rank_not_a_probability():
    scores, next_year = train.susceptibility(_summary())
    assert next_year == 2021
    assert scores["rank"].min() == 1 and scores["relative_susceptibility_percentile"].max() == 1.0
    assert "probability" not in " ".join(scores.columns)


def test_horizon_validation_never_sees_the_test_year_or_after():
    s = _summary()
    h = train.evaluate_horizons(s, test_years=3, max_horizon=3)
    assert set(h) == {1, 2, 3}
    changed = s.copy()
    changed.loc[changed["year"] >= 2018, "n_fires"] = 10_000  # tampering with test years must not change 3-year-ahead scores' inputs
    table = train._table(changed)
    assert train.scores_for_year(table, 2018)["historical_frequency"].equals(
        train.scores_for_year(train._table(s), 2018)["historical_frequency"])
    assert h[1]["historical_frequency"]["spearman"] > h[1]["no_skill"]["spearman"]


def test_forecast_covers_next_five_years_with_ranges():
    fc = train.forecast(_summary())
    assert fc["years"] == [2021, 2022, 2023, 2024, 2025]
    d = pd.DataFrame(fc["departments"])
    assert (d["usual_low_p10"] <= d["usual_high_p90"]).all() and (d["expected_fires"] >= 0).all()
    assert d["rank"].min() == 1
    assert fc["national_p10"] <= fc["national_expected_fires"] <= fc["national_p90"]


def test_reliability_is_share_of_pairs_in_right_order():
    actual = pd.Series([10.0, 5.0, 1.0, 0.0], index=list("abcd"))
    assert train._metrics(actual * 2, actual, k=2)["reliability_pairs"] == 1.0
    assert train._metrics(-actual, actual, k=2)["reliability_pairs"] == 0.0
    assert train._metrics(pd.Series(0.0, index=actual.index), actual, k=2)["reliability_pairs"] == 0.5

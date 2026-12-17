"""Model 3 (extension): relative ignition susceptibility per department, historical-frequency baseline.

Unit: department x year, from data/reference/bdiff_department_year.csv. A score for year Y only uses years < Y.
Validation: the last `test_years` years are scored one by one with an expanding history (train on older years,
test on more recent ones, never the reverse). The score is a RANK of relative susceptibility, not a probability.

    python -m src.models.ignition.train --test-years 5
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr

from src.history.bdiff import ROOT, SUMMARY_CSV, load_summary

RESULTS_JSON = ROOT / "data" / "reference" / "ignition_baseline.json"
REPORT_MD = ROOT / "docs" / "ignition_evaluation.md"
TOP_K = 10
MIN_TRAIN_YEARS = 5
FORECAST_YEARS = 5


def _table(summary: pd.DataFrame) -> pd.DataFrame:
    """department x year matrix of fire counts; NaN where the source has no data."""
    s = summary.copy()
    s.loc[s["status"] != "reported", "n_fires"] = pd.NA
    return s.pivot(index="department", columns="year", values="n_fires").astype(float)


def scores_for_year(table: pd.DataFrame, year: int) -> dict[str, pd.Series]:
    """Scores of every method for `year`, computed from years strictly before it."""
    past = table.loc[:, [y for y in table.columns if y < year]]
    if past.shape[1] == 0:
        raise ValueError(f"No history before {year}")
    return {
        "historical_frequency": past.mean(axis=1, skipna=True),
        "last_year": past.iloc[:, -1],
        "no_skill": pd.Series(0.0, index=table.index),
    }


def _metrics(score: pd.Series, actual: pd.Series, k: int) -> dict:
    ok = score.notna() & actual.notna()
    score, actual = score[ok], actual[ok]
    if score.nunique() > 1:
        rho = float(spearmanr(score, actual).statistic)
        pair_accuracy = (float(kendalltau(score, actual).statistic) + 1) / 2
        ranked = score.sample(frac=1.0, random_state=0).sort_values(ascending=False, kind="mergesort")
        top_pred = set(ranked.index[:k])
    else:
        rho = 0.0
        pair_accuracy = 0.5
        top_pred = set(actual.sample(n=k, random_state=0).index)
    top_true = set(actual.sort_values(ascending=False, kind="mergesort").index[:k])
    share = float(actual[list(top_pred)].sum() / actual.sum()) if actual.sum() > 0 else float("nan")
    return {"reliability_pairs": pair_accuracy, "spearman": rho, f"top{k}_overlap": len(top_pred & top_true) / k, f"top{k}_share_of_fires": share,
            "mae_fires": float((score - actual).abs().mean()), "n_departments": int(ok.sum())}


def evaluate(summary: pd.DataFrame, test_years: int, k: int = TOP_K) -> dict:
    table = _table(summary)
    years = sorted(table.columns)
    if len(years) < MIN_TRAIN_YEARS + test_years:
        raise ValueError(f"{len(years)} years available, need at least {MIN_TRAIN_YEARS + test_years}")
    tests = years[-test_years:]
    per_year = {}
    for y in tests:
        actual = table[y]
        per_year[int(y)] = {m: _metrics(s, actual, k) for m, s in scores_for_year(table, y).items()}
    methods = list(next(iter(per_year.values())))
    mean = {m: {key: float(np.nanmean([per_year[y][m][key] for y in per_year])) for key in per_year[tests[0]][m]}
            for m in methods}
    return {"train_years_first": int(years[0]), "test_years": [int(y) for y in tests], "per_year": per_year,
            "mean": mean, "top_k": k}


def evaluate_horizons(summary: pd.DataFrame, test_years: int = 5, max_horizon: int = FORECAST_YEARS,
                      k: int = TOP_K) -> dict:
    """Skill when predicting h years ahead: test year Y is scored from years <= Y - h only."""
    table = _table(summary)
    years = sorted(table.columns)
    tests = years[-test_years:]
    out = {}
    for h in range(1, max_horizon + 1):
        rows = {m: [] for m in ("historical_frequency", "no_skill")}
        for y in tests:
            cutoff = y - h + 1
            if len([c for c in years if c < cutoff]) < MIN_TRAIN_YEARS:
                continue
            scores = scores_for_year(table, cutoff)
            for m in rows:
                rows[m].append(_metrics(scores[m], table[y], k))
        out[h] = {m: {key: float(np.nanmean([r[key] for r in v])) for key in v[0]} for m, v in rows.items() if v}
    return out


def forecast(summary: pd.DataFrame, n_years: int = FORECAST_YEARS) -> dict:
    """Expected fires per department for the next n_years, from all observed years (historical frequency).

    With this method the expected value, and so the ranking, is the same for every future year: no new
    information exists after the last observed year. Only the expected reliability changes with the horizon.
    """
    table = _table(summary)
    last = int(max(table.columns))
    expected = table.mean(axis=1, skipna=True)
    deps = pd.DataFrame({"department": table.index, "expected_fires": expected.round(1).values,
                         "usual_low_p10": table.quantile(0.1, axis=1).round(0).values,
                         "usual_high_p90": table.quantile(0.9, axis=1).round(0).values})
    deps["rank"] = deps["expected_fires"].rank(ascending=False, method="min").astype(int)
    deps["relative_susceptibility_percentile"] = deps["expected_fires"].rank(pct=True).round(3)
    national = table.sum(axis=0, min_count=1)
    return {"last_observed_year": last, "years": list(range(last + 1, last + n_years + 1)),
            "national_expected_fires": round(float(national.mean()), 0),
            "national_p10": round(float(national.quantile(0.1)), 0),
            "national_p90": round(float(national.quantile(0.9)), 0),
            "departments": deps.sort_values("rank").to_dict(orient="records")}


def susceptibility(summary: pd.DataFrame) -> pd.DataFrame:
    """Relative susceptibility for the year after the data, from the full history (historical frequency)."""
    table = _table(summary)
    next_year = int(max(table.columns)) + 1
    freq = scores_for_year(table, next_year)["historical_frequency"]
    out = pd.DataFrame({"department": freq.index, "mean_fires_per_year": freq.round(2).values,
                        "years_with_data": table.notna().sum(axis=1).values})
    out["rank"] = out["mean_fires_per_year"].rank(ascending=False, method="min").astype(int)
    out["relative_susceptibility_percentile"] = out["mean_fires_per_year"].rank(pct=True).round(3)
    return out.sort_values("rank").reset_index(drop=True), next_year


def run(test_years: int) -> dict:
    summary = load_summary()
    if summary is None:
        raise SystemExit(f"{SUMMARY_CSV} missing: run python -m src.history.bdiff first")
    ev = evaluate(summary, test_years)
    scores, next_year = susceptibility(summary)
    horizons = evaluate_horizons(summary, test_years)
    fc = forecast(summary)
    result = {"generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "unit": "department x year", "source": "data/reference/bdiff_department_year.csv",
              "score_type": "relative_susceptibility (rank, not a probability)",
              "method": "historical_frequency: mean number of reported fires per year over all previous years",
              "validation_protocol": "temporal: each test year is scored from strictly earlier years only",
              "scored_year": next_year, **ev, "scores": scores.to_dict(orient="records"),
              "horizon_metrics": horizons, "forecast": fc}
    RESULTS_JSON.write_text(json.dumps(result, indent=2), encoding="utf-8")

    k = ev["top_k"]
    rows = "\n".join(f"| {m} | {v['reliability_pairs']:.0%} | {v['spearman']:.3f} | {v[f'top{k}_overlap']:.2f} | {v[f'top{k}_share_of_fires']:.2f} | "
                     f"{v['mae_fires']:.1f} |" for m, v in ev["mean"].items())
    hrows = "\n".join(f"| {h} | {v['historical_frequency']['reliability_pairs']:.0%} | {v['historical_frequency']['spearman']:.3f} | "
                      f"{v['historical_frequency'][f'top{k}_overlap']:.2f} | {v['historical_frequency']['mae_fires']:.1f} |"
                      for h, v in horizons.items())
    REPORT_MD.write_text(f"""# Model 3 (extension): relative ignition susceptibility, evaluation

Generated by `python -m src.models.ignition.train` on {result['generated_utc'][:16]} UTC. Numbers come from
`data/reference/ignition_baseline.json`; nothing is typed by hand.

- Unit: department x year (BDIFF forest fires, aggregated from communes). Department-years without data are excluded.
- Method: historical frequency = mean number of reported fires per year over all previous years.
- Validation: years {ev['test_years'][0]}–{ev['test_years'][-1]} are each scored from earlier years only
  (history starts in {ev['train_years_first']}). Compared with `last_year` (persistence) and `no_skill` (same score everywhere).
- Metrics, averaged over the test years: Spearman rank correlation between score and observed fires;
  share of the observed top {k} departments found in the predicted top {k}; share of all fires that fell in the predicted top {k}.

Reliability = share of department pairs put in the right order (the one ranked higher really had more fires);
50 % is chance, 100 % is perfect (Kendall's tau-b rescaled: (tau + 1) / 2).

| method | reliability | Spearman | top-{k} overlap | top-{k} share of fires | mean abs. error (fires) |
|---|---|---|---|---|---|
{rows}

## Forecast {fc['years'][0]}–{fc['years'][-1]} and reliability by horizon
Expected fires = historical frequency over {ev['train_years_first']}–{fc['last_observed_year']}, the same for every future year.
Expected national total: {fc['national_expected_fires']:.0f} fires per year (usual range {fc['national_p10']:.0f}–{fc['national_p90']:.0f}, 10th–90th percentile of past years).
Reliability below is measured on {ev['test_years'][0]}–{ev['test_years'][-1]}, predicting each year h years ahead.

| years ahead | reliability | Spearman | top-{k} overlap | mean abs. error (fires) |
|---|---|---|---|---|
{hrows}

## Limits
- A relative ranking and an expected yearly count from history: not a probability and not a forecast of a given fire.
- Fire history only: no weather, vegetation, terrain or human pressure features.
- Departments absent from BDIFF are not scored; years without records are non-observations, not proof of no fire.
- Reporting practices may differ between departments and years, which biases any ranking built on counts.
""", encoding="utf-8")
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-years", type=int, default=5)
    r = run(ap.parse_args().test_years)
    for m, v in r["mean"].items():
        k = r["top_k"]
        print(f"{m:22s} reliability={v['reliability_pairs']:.0%} spearman={v['spearman']:.3f} "
              f"top{k}_overlap={v['top%d_overlap' % k]:.2f}")
    print(f"Wrote {RESULTS_JSON.relative_to(ROOT)} and {REPORT_MD.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

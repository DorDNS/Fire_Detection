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
from scipy.stats import spearmanr

from src.history.bdiff import ROOT, SUMMARY_CSV, load_summary

RESULTS_JSON = ROOT / "data" / "reference" / "ignition_baseline.json"
REPORT_MD = ROOT / "docs" / "ignition_evaluation.md"
TOP_K = 10
MIN_TRAIN_YEARS = 5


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
        ranked = score.sample(frac=1.0, random_state=0).sort_values(ascending=False, kind="mergesort")
        top_pred = set(ranked.index[:k])
    else:
        rho = 0.0
        top_pred = set(actual.sample(n=k, random_state=0).index)
    top_true = set(actual.sort_values(ascending=False, kind="mergesort").index[:k])
    share = float(actual[list(top_pred)].sum() / actual.sum()) if actual.sum() > 0 else float("nan")
    return {"spearman": rho, f"top{k}_overlap": len(top_pred & top_true) / k, f"top{k}_share_of_fires": share,
            "n_departments": int(ok.sum())}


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
    result = {"generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "unit": "department x year", "source": "data/reference/bdiff_department_year.csv",
              "score_type": "relative_susceptibility (rank, not a probability)",
              "method": "historical_frequency: mean number of reported fires per year over all previous years",
              "validation_protocol": "temporal: each test year is scored from strictly earlier years only",
              "scored_year": next_year, **ev, "scores": scores.to_dict(orient="records")}
    RESULTS_JSON.write_text(json.dumps(result, indent=2), encoding="utf-8")

    k = ev["top_k"]
    rows = "\n".join(f"| {m} | {v['spearman']:.3f} | {v[f'top{k}_overlap']:.2f} | {v[f'top{k}_share_of_fires']:.2f} |"
                     for m, v in ev["mean"].items())
    REPORT_MD.write_text(f"""# Model 3 (extension): relative ignition susceptibility, evaluation

Generated by `python -m src.models.ignition.train` on {result['generated_utc'][:16]} UTC. Numbers come from
`data/reference/ignition_baseline.json`; nothing is typed by hand.

- Unit: department x year (BDIFF forest fires, aggregated from communes). Department-years without data are excluded.
- Method: historical frequency = mean number of reported fires per year over all previous years.
- Validation: years {ev['test_years'][0]}–{ev['test_years'][-1]} are each scored from earlier years only
  (history starts in {ev['train_years_first']}). Compared with `last_year` (persistence) and `no_skill` (same score everywhere).
- Metrics, averaged over the test years: Spearman rank correlation between score and observed fires;
  share of the observed top {k} departments found in the predicted top {k}; share of all fires that fell in the predicted top {k}.

| method | Spearman | top-{k} overlap | top-{k} share of fires |
|---|---|---|---|
{rows}

## Limits
- A relative ranking of departments, not a probability and not a forecast of a given fire.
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
        print(f"{m:22s} spearman={v['spearman']:.3f} top{r['top_k']}_overlap={v[f'top{r['top_k']}_overlap']:.2f}")
    print(f"Wrote {RESULTS_JSON.relative_to(ROOT)} and {REPORT_MD.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

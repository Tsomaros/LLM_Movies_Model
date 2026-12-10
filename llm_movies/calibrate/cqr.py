"""Split-conformal calibration (CQR): one width per target, q10 - w and q90 + w, fitted on the calibration split.

    python -m llm_movies.calibrate.cqr --run final [--data DIR]

Fits the widths on the calibration rows of films.parquet, uploads runs/<run>/calibration.json to the model repo and writes
reports/phase3_calibration.md with validation coverage before and after. locked.parquet is never read.
"""

from __future__ import annotations

import argparse
import json
import math
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from llm_movies.data import hub_store
from llm_movies.data.export import FILMS_FILE
from llm_movies.eval.metrics import revenue_metrics, score_metrics
from llm_movies.model.config import TrainConfig

if TYPE_CHECKING:
    from llm_movies.inference.predictor import Predictor  # imported lazily in run: predictor imports this module

REPORT = Path("reports/phase3_calibration.md")
_COLUMNS = ("revenue_log", "score")  # in TARGETS order


def fit_width(pred: np.ndarray, true: np.ndarray, alpha: float = 0.2) -> float:
    """The conformal width of (N, 3) quantiles: the ceil((N + 1)(1 - alpha))-th smallest of max(q10 - y, y - q90), or
    the largest when that rank exceeds N."""
    pred, true = np.asarray(pred, dtype=float), np.asarray(true, dtype=float)
    n = len(true)
    if n == 0:
        raise ValueError("cannot fit a width on empty input")
    scores = np.sort(np.maximum(pred[:, 0] - true, true - pred[:, 2]))
    rank = math.ceil(round((n + 1) * (1 - alpha), 9))  # rounded first: 10 * (1 - 0.7) is 3.0000000000000004
    return float(scores[min(rank, n) - 1])


@dataclass(frozen=True)
class Calibration:
    revenue_width: float  # in revenue_log units
    score_width: float
    n_revenue: int
    n_score: int
    alpha: float
    run_name: str
    fitted_split: str = "calibration"

    def to_json(self) -> str:
        return json.dumps(asdict(self))

    @classmethod
    def from_json(cls, text: str) -> Calibration:
        return cls(**json.loads(text))


def apply(pred: np.ndarray, cal: Calibration) -> np.ndarray:
    """Widened copy of (N, 2, 3). q10 and q90 never pass the median; the score is then kept in [0, 10]."""
    out = pred.copy()
    widths = np.array([cal.revenue_width, cal.score_width], dtype=out.dtype)
    out[:, :, 0] = np.minimum(out[:, :, 0] - widths, out[:, :, 1])
    out[:, :, 2] = np.maximum(out[:, :, 2] + widths, out[:, :, 1])
    out[:, 1] = np.clip(out[:, 1], 0.0, 10.0)
    return out


def _known(df: pd.DataFrame, column: str) -> tuple[np.ndarray, np.ndarray]:
    """(mask of the films with a known value, those values)."""
    true = pd.to_numeric(df[column], errors="coerce").to_numpy(dtype=float)
    known = ~np.isnan(true)
    return known, true[known]


def fit_calibration(predictor: Predictor, df: pd.DataFrame, alpha: float = 0.2) -> Calibration:
    """Widths from the raw predictions of df's calibration rows; every other split is ignored."""
    rows = df[df["split"] == "calibration"]
    pred = predictor.predict_frame(rows, calibrated=False)
    widths, counts = [], []
    for k, column in enumerate(_COLUMNS):
        known, true = _known(rows, column)
        if not len(true):
            raise ValueError(f"no calibration film has a known {column}")
        widths.append(fit_width(pred[known, k], true, alpha))
        counts.append(len(true))
    return Calibration(*widths, *counts, alpha=alpha, run_name=predictor.cfg.run_name)


def _report(predictor: Predictor, df: pd.DataFrame, cal: Calibration) -> str:
    val = df[df["split"] == "validation"]
    raw = predictor.predict_frame(val, calibrated=False)
    (rev, rev_true), (sco, sco_true) = (_known(val, c) for c in _COLUMNS)
    results = []  # per version of the predictions: [(coverage, width) for revenue, then for score]
    for pred in (raw, apply(raw, cal)):
        revenue = revenue_metrics(pred[rev, 0], rev_true)
        score = score_metrics(pred[sco, 1], sco_true, np.ones(len(sco_true)))  # coverage and width are unweighted
        results.append([(revenue["coverage_80"], revenue["median_width_x"]), (score["coverage_80"], score["median_width"])])
    before, after = results
    fitted = (
        f"Model `{predictor.model_version}`, alpha {cal.alpha} (target coverage {1 - cal.alpha:.0%}), widths fitted on the "
        f"{cal.fitted_split} split."
    )
    lines = [
        "# Phase 3 calibration",
        "",
        fitted,
        "",
        "| target | width | calibration films |",
        "|---|---|---|",
        f"| revenue | {cal.revenue_width:.4f} | {cal.n_revenue} |",
        f"| score | {cal.score_width:.4f} | {cal.n_score} |",
        "",
        "The revenue width is in natural-log dollars, the score width in score points.",
        "",
        f"## Check on the {len(val)} validation films",
        "",
        f"Films with a known value: revenue {len(rev_true)}, score {len(sco_true)}.",
        "",
        "| target | coverage before | coverage after | median width before | median width after |",
        "|---|---|---|---|---|",
        f"| revenue | {before[0][0]:.1%} | {after[0][0]:.1%} | {before[0][1]:.2f}x | {after[0][1]:.2f}x |",
        f"| score | {before[1][0]:.1%} | {after[1][0]:.1%} | {before[1][1]:.2f} | {after[1][1]:.2f} |",
        "",
        "Median width is the ratio p90 / p10 for revenue and the difference p90 - p10 for score.",
        "",
    ]
    return "\n".join(lines)


def run(
    run_name: str = "final",
    data: Path | None = None,
    *,
    api=None,
    lm=None,
    tokenizer=None,
    device=None,
    hub_repo: str = TrainConfig.hub_repo,
    out: Path = REPORT,
    alpha: float = 0.2,
) -> Calibration:
    """Fit the run's widths, upload them, write the report. `data` is films.parquet or its folder (default: downloaded)."""
    from llm_movies.inference.predictor import Predictor

    api = api or hub_store.make_api()
    predictor = Predictor.from_hub(run_name, api=api, lm=lm, tokenizer=tokenizer, device=device, hub_repo=hub_repo)
    with tempfile.TemporaryDirectory() as tmp:
        if data is None:  # only films.parquet; the locked file is never fetched
            path = hub_store.download_file(predictor.cfg.data_repo, FILMS_FILE, Path(tmp), api=api)
        else:
            path = Path(data) / FILMS_FILE if Path(data).is_dir() else Path(data)
        df = pd.read_parquet(path)
    cal = fit_calibration(predictor, df, alpha)
    report = _report(predictor, df, cal)
    name = f"runs/{run_name}/calibration.json"
    hub_store.upload_files({name: cal.to_json().encode()}, hub_repo, api=api, message=f"{run_name} calibration", repo_type="model")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(report, encoding="utf-8", newline="\n")
    return cal


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Fit conformal widths for a trained run and report validation coverage.")
    parser.add_argument("--run", default="final", help="run name on the model repo")
    parser.add_argument("--data", type=Path, help="folder with films.parquet (default: downloaded from the run's data_repo)")
    parser.add_argument("--out", type=Path, default=REPORT, help="where to write the report")
    args = parser.parse_args(argv)
    cal = run(args.run, args.data, out=args.out)
    print(f"uploaded runs/{args.run}/calibration.json: {cal.to_json()}\nwrote {args.out}")


if __name__ == "__main__":
    main()

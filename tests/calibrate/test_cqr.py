import copy
import io
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from hub_fakes import FakeHub
from inference.test_predictor import CFG, _frame

from llm_movies.calibrate import cqr
from llm_movies.calibrate.cqr import Calibration, apply, fit_calibration, fit_width, run
from llm_movies.eval.metrics import revenue_metrics, score_metrics
from llm_movies.inference.predictor import Predictor
from llm_movies.model.checkpoint import save_checkpoint
from llm_movies.model.data import TargetScaler
from llm_movies.model.predictor import build_predictor


def _cal(revenue_width, score_width):
    return Calibration(revenue_width, score_width, n_revenue=10, n_score=10, alpha=0.2, run_name="t")


def _intervals(rows):
    """(N, 3) quantiles with q10 = q50 = q90 = 0, so a film's score is the distance of its truth from 0."""
    return np.zeros((len(rows), 3))


def test_width_rank_hand_worked():
    # scores are y - q90 above the interval and q10 - y below it: 7, 2, 9, 4, 1, 10, 3, 8, 5, 6 in some order
    pred = np.tile([-1.0, 0.0, 1.0], (10, 1))
    true = np.array([8.0, -3.0, 10.0, -5.0, 2.0, -11.0, 4.0, -9.0, 6.0, -7.0])
    assert fit_width(pred, true, alpha=0.2) == 9.0  # ceil(11 * 0.8) = 9th smallest
    assert fit_width(pred, true) == 9.0  # 0.2 is the default


def test_width_rank_beyond_n_and_float_noise():
    assert fit_width(_intervals([0, 1, 2]), np.array([3.0, 1.0, 2.0])) == 3.0  # ceil(4 * 0.8) = 4 > 3: the largest
    # (9 + 1) * (1 - 0.7) is 3.0000000000000004 in floats; the rank is still 3, not 4
    assert fit_width(_intervals(range(9)), np.arange(1.0, 10.0), alpha=0.7) == 3.0
    # a film well inside its interval has a negative score
    assert fit_width(np.array([[-5.0, 0.0, 5.0]]), np.array([1.0])) == -4.0
    with pytest.raises(ValueError):
        fit_width(np.empty((0, 3)), np.empty(0))


def test_coverage_on_exchangeable_synthetic():
    rng = np.random.default_rng(0)

    def draw(n):
        centre = np.stack([rng.uniform(15.0, 19.0, n), rng.uniform(4.0, 6.0, n)], axis=1)
        pred = centre[:, :, None] + np.array([-0.674, 0.0, 0.674])  # about 50% coverage for standard normal noise
        return pred, centre + rng.standard_normal((n, 2))

    def coverage(pred, true):
        return ((pred[:, :, 0] <= true) & (true <= pred[:, :, 2])).mean(axis=0)

    pred, true = draw(2000)
    new_pred, new_true = draw(20_000)
    assert np.all(coverage(new_pred, new_true) < 0.55)  # precondition: far from 80%, so the widths have work to do
    cal = _cal(fit_width(pred[:, 0], true[:, 0]), fit_width(pred[:, 1], true[:, 1]))
    assert np.all(np.abs(coverage(apply(new_pred, cal), new_true) - 0.8) <= 0.02)


def test_widths_are_applied_per_target():
    pred = np.array([[[14.0, 17.0, 20.0], [4.0, 6.0, 7.0]]])
    np.testing.assert_allclose(apply(pred, _cal(1.5, 0.5)), [[[12.5, 17.0, 21.5], [3.5, 6.0, 7.5]]])


def test_negative_width_keeps_order():
    pred = np.array([[[14.0, 15.0, 20.0], [4.0, 6.0, 6.5]]])
    # revenue shrinks by 2: q10 would pass the median, q90 would not. Score shrinks by 1: q90 would pass the median.
    np.testing.assert_allclose(apply(pred, _cal(-2.0, -1.0)), [[[15.0, 15.0, 18.0], [5.0, 6.0, 6.0]]])


def test_score_clipped_to_0_10():
    pred = np.array([[[0.5, 5.0, 9.5], [0.5, 5.0, 9.5]], [[10.2, 10.5, 11.0], [10.2, 10.5, 11.0]], [[-2.0, -1.0, 0.5], [-2.0, -1.0, 0.5]]])
    out = apply(pred, _cal(1.0, 1.0))
    np.testing.assert_allclose(out[:, 1], [[0.0, 5.0, 10.0], [9.2, 10.0, 10.0], [0.0, 0.0, 1.5]])
    np.testing.assert_allclose(out[:, 0], [[-0.5, 5.0, 10.5], [9.2, 10.5, 12.0], [-3.0, -1.0, 1.5]])  # revenue never is


def test_median_never_moves():
    rng = np.random.default_rng(1)
    pred = np.sort(rng.uniform(0.0, 10.0, (200, 2, 3)), axis=2).astype(np.float32)
    before = pred.copy()
    for width in (-20.0, -1.0, 0.0, 1.0, 20.0):
        out = apply(pred, _cal(width, width))
        np.testing.assert_array_equal(out[:, :, 1], before[:, :, 1])
        assert np.all(out[:, :, 0] <= out[:, :, 1]) and np.all(out[:, :, 1] <= out[:, :, 2])
    np.testing.assert_array_equal(pred, before)  # the input is not changed


def test_json_roundtrip():
    cal = Calibration(revenue_width=0.25, score_width=-0.125, n_revenue=7, n_score=9, alpha=0.1, run_name="final")
    assert Calibration.from_json(cal.to_json()) == cal
    assert cal.fitted_split == "calibration"
    assert '"fitted_split": "calibration"' in cal.to_json()


def test_fit_reads_only_calibration_rows():
    # intervals are one point, 1 for revenue and 0 for score, so a film's conformity score is |truth - that point|
    df = pd.DataFrame(
        {
            "split": ["train"] * 3 + ["calibration"] * 4 + ["validation"] * 3,
            "revenue_log": [100.0] * 3 + [1.0, 2.0, None, 3.0] + [200.0] * 3,
            "score": [100.0] * 3 + [4.0, None, None, 5.0] + [200.0] * 3,
        }
    )
    asked = []

    def predict_frame(rows, calibrated=True):
        asked.append(calibrated)
        pred = np.zeros((len(rows), 2, 3))
        pred[:, 0] = 1.0
        return pred

    predictor = SimpleNamespace(cfg=SimpleNamespace(run_name="r"), predict_frame=predict_frame)
    cal = fit_calibration(predictor, df)
    # fewer than 4 known rows, so the width is the largest score of the calibration rows: revenue 3 - 1, score 5 - 0
    assert cal == Calibration(revenue_width=2.0, score_width=5.0, n_revenue=3, n_score=2, alpha=0.2, run_name="r")
    assert asked == [False]  # widths are fitted on raw predictions, never on already widened ones
    assert fit_calibration(predictor, df, alpha=0.6).revenue_width == 1.0  # ceil(4 * 0.4) = 2nd smallest of 0, 1, 2
    for column in ("revenue_log", "score"):
        with pytest.raises(ValueError, match=column):
            fit_calibration(predictor, df.assign(**{column: None}))


class _RepoSpyHub(FakeHub):
    """FakeHub keeps one dict for every repo, so remember which repo each file came from or went to."""

    def __init__(self):
        super().__init__()
        self.sources, self.targets = {}, {}

    def hf_hub_download(self, repo_id, filename, repo_type=None, local_dir=None):
        self.sources[filename] = (repo_id, repo_type)
        return super().hf_hub_download(repo_id, filename, repo_type, local_dir)

    def create_commit(self, repo_id, repo_type, operations, commit_message):
        self.targets.update({op.path_in_repo: (repo_id, repo_type) for op in operations})
        super().create_commit(repo_id, repo_type, operations, commit_message)


def test_run_report_numbers_hand_worked(monkeypatch, tmp_path):
    # raw intervals: revenue [16, 18] around 17, score [5, 7] around 6
    def predict_frame(rows, calibrated=True):
        pred = np.tile([[16.0, 17.0, 18.0], [5.0, 6.0, 7.0]], (len(rows), 1, 1))
        return pred + 100.0 if calibrated else pred  # neither the fit nor the report may use calibrated output

    def from_hub(cls, run_name, **kw):
        return SimpleNamespace(
            cfg=SimpleNamespace(run_name=run_name, data_repo="me/data"), model_version="t@step10", predict_frame=predict_frame
        )

    monkeypatch.setattr(Predictor, "from_hub", classmethod(from_hub))
    df = pd.DataFrame(
        {
            "split": ["calibration"] * 5 + ["validation"] * 5,
            # calibration scores max(q10 - y, y - q90): revenue -1, 0.5, 0, -1 (width 0.5); score -1, 2, -1, -1, -1 (width 2)
            "revenue_log": [17.0, 18.5, 16.0, 17.0, None] + [17.0, 18.25, 15.75, 20.0, None],
            "score": [6.0, 9.0, 6.0, 6.0, 6.0] + [6.0, 8.5, 4.0, 9.5, 5.5],
        }
    )
    df.to_parquet(tmp_path / "other_name.parquet")
    hub = FakeHub()
    out = tmp_path / "new" / "report.md"

    cal = run("t", tmp_path / "other_name.parquet", api=hub, out=out)  # data may name the file itself

    assert cal == Calibration(revenue_width=0.5, score_width=2.0, n_revenue=4, n_score=5, alpha=0.2, run_name="t")
    report = out.read_text(encoding="utf-8")
    assert "alpha 0.2 (target coverage 80%)" in report and "5 validation films" in report
    assert "Films with a known value: revenue 4, score 5." in report
    assert "| revenue | 0.5000 | 4 |" in report and "| score | 2.0000 | 5 |" in report
    # revenue: 1 of 4 known films inside [16, 18], 3 inside [15.5, 18.5]; widths exp(2) and exp(3)
    assert "| revenue | 25.0% | 75.0% | 7.39x | 20.09x |" in report
    # score: 2 of 5 inside [5, 7] (6, 5.5), 4 inside [3, 9] (also 8.5, 4); widths 2 and 6
    assert "| score | 40.0% | 80.0% | 2.00 | 6.00 |" in report


def test_main_passes_its_arguments_to_run(monkeypatch, tmp_path):
    calls = []

    def fake_run(run_name="final", data=None, **kw):
        calls.append((run_name, data, kw))
        return _cal(1.0, 1.0)

    monkeypatch.setattr(cqr, "run", fake_run)
    cqr.main(["--run", "e1", "--data", str(tmp_path), "--out", str(tmp_path / "r.md")])
    cqr.main([])
    assert calls == [
        ("e1", tmp_path, {"out": tmp_path / "r.md"}),
        ("final", None, {"out": Path("reports/phase3_calibration.md")}),
    ]


def test_run_fits_uploads_and_reports(tiny_lm, tiny_tokenizer, tmp_path):
    hub = _RepoSpyHub()
    scaler = TargetScaler([17.0, 6.5], [1.5, 0.8])
    cfg = replace(CFG, data_repo="me/data")  # not the default, so a hardcoded repo name shows
    save_checkpoint(build_predictor(cfg, lm=copy.deepcopy(tiny_lm)), scaler, cfg, {"step": 10}, "best", api=hub)
    df = _frame(12).assign(split=["train"] * 2 + ["calibration"] * 5 + ["validation"] * 5)
    buffer = io.BytesIO()
    df.to_parquet(buffer)
    hub.files["films.parquet"], hub.files["locked.parquet"] = buffer.getvalue(), b"locked"

    def call(**kw):
        out = tmp_path / "report.md"
        kw.update(api=hub, lm=copy.deepcopy(tiny_lm), tokenizer=tiny_tokenizer, device="cpu", hub_repo="me/runs", out=out)
        return run("t", **kw), out.read_text(encoding="utf-8")

    cal, report = call()
    assert Calibration.from_json(hub.files["runs/t/calibration.json"].decode()) == cal
    assert "films.parquet" in hub.downloads and "locked.parquet" not in hub.downloads
    assert hub.sources["films.parquet"] == ("me/data", "dataset")
    assert hub.targets["runs/t/calibration.json"] == ("me/runs", "model")
    # revenue is unknown for films 1, 5 and 9, the score for films 2 and 7
    assert (cal.n_revenue, cal.n_score) == (4, 4)

    loaded = Predictor.from_hub("t", api=hub, lm=copy.deepcopy(tiny_lm), tokenizer=tiny_tokenizer, device="cpu", hub_repo="me/runs")
    assert loaded.calibration.to_json() == cal.to_json()
    val = df[df["split"] == "validation"]
    raw = loaded.predict_frame(val, calibrated=False)
    revenue, score = val["revenue_log"].notna().to_numpy(), val["score"].notna().to_numpy()
    rows = []
    for pred in (raw, apply(raw, cal)):
        r = revenue_metrics(pred[revenue, 0], val["revenue_log"][revenue].to_numpy())
        s = score_metrics(pred[score, 1], val["score"][score].to_numpy(), np.ones(score.sum()))
        rows.append((r["coverage_80"], r["median_width_x"], s["coverage_80"], s["median_width"]))
    before, after = rows
    assert f"| revenue | {before[0]:.1%} | {after[0]:.1%} | {before[1]:.2f}x | {after[1]:.2f}x |" in report
    assert f"| score | {before[2]:.1%} | {after[2]:.1%} | {before[3]:.2f} | {after[3]:.2f} |" in report
    assert before[1] != after[1] and before[3] != after[3]  # so the two columns cannot be swapped unnoticed
    assert f"| revenue | {cal.revenue_width:.4f} | 4 |" in report and f"| score | {cal.score_width:.4f} | 4 |" in report
    assert "t@step10" in report and "5 validation films" in report
    assert "Films with a known value: revenue 4, score 4." in report

    # a second run, with a calibration.json already there and a local data folder, gives the same widths and report
    df.to_parquet(tmp_path / "films.parquet")
    hub.downloads.clear()
    assert call(data=tmp_path) == (cal, report)
    assert "films.parquet" not in hub.downloads

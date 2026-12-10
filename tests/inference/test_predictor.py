import copy
from dataclasses import asdict, replace

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from hub_fakes import FakeHub

from llm_movies.calibrate.cqr import Calibration, apply
from llm_movies.eval.metrics import revenue_metrics, score_metrics
from llm_movies.inference.predictor import Predictor
from llm_movies.model.checkpoint import save_checkpoint
from llm_movies.model.config import TrainConfig
from llm_movies.model.data import FilmDataset, TargetScaler
from llm_movies.model.loss import pinball_loss
from llm_movies.model.predictor import build_predictor
from llm_movies.model.train import evaluate
from llm_movies.prompt.render import render
from llm_movies.prompt.resolve import ResolvedFilm

# max_len large enough that no line of the prompt (Budget and Synopsis come last) is truncated away
CFG = TrainConfig(
    run_name="t", base_model="unused", hub_repo="me/runs", max_len=768, batch_size=4, lora_r=4,
    drop_groups=("budget",), anonymize=True,
)


def _person(name):
    return {"name": name, "films": 5, "revenue_usd": 1e8, "score": 7.0, "wins": 1, "nominations": 2}


def _film(i=0):
    return ResolvedFilm(
        genres=["Drama"], release_year=2010 + i, release_month=5, release_day=14, runtime=90 + 7 * i, language="en",
        certification="PG-13", release_type="Wide", countries=["US"], themes=["Heist"], budget=5e7,
        synopsis=" ".join(["A crew plans one last job."] * (1 + i % 3)), tagline="One last job.",
        source_material="Original", franchise="Heist Saga", installment=2, director=_person("Dina Dir"),
        writers=[_person("Wanda Wri")], cast=[_person("Carl Cast")] * (1 + i % 2), producers=[_person("Pat Pro")],
        composer=_person("Cora Comp"), distributor={"name": "Big Dist", "films": 40, "revenue_usd": 1e9, "score": 6.5},
        companies=[{"name": "Studio One", "films": 9, "revenue_usd": 5e8, "score": 6.8}], competition=3,
        collaborations=1, director_age=45, lead_age=38, source_strength=2,
    )


def _frame(n=10):
    return pd.DataFrame(
        {
            "resolved_json": [_film(i).to_json() for i in range(n)],
            "revenue_log": [None if i % 4 == 1 else 16.0 + 0.3 * i for i in range(n)],
            "score": [None if i % 5 == 2 else 5.0 + 0.3 * i for i in range(n)],
            "score_weight": [None if i % 5 == 2 else 3.0 + i for i in range(n)],
        }
    )


@pytest.fixture
def base(tiny_lm):
    return copy.deepcopy(tiny_lm)  # pristine: build_predictor wraps the lm it gets in place


@pytest.fixture
def scaler():
    return TargetScaler([17.0, 6.5], [1.5, 0.8])


@pytest.fixture
def save(base, scaler):
    """Save a checkpoint with non-trivial LoRA and head weights to a fake Hub; returns (hub, the saved model)."""

    def _save(cfg=CFG, hub=None):
        hub = hub or FakeHub()
        torch.manual_seed(1)
        model = build_predictor(cfg, lm=copy.deepcopy(base))
        with torch.no_grad():
            for p in model.parameters():
                if p.requires_grad:
                    p.add_(torch.randn_like(p) * 0.1)
        save_checkpoint(model, scaler, cfg, {"step": 10}, "best", api=hub)
        return hub, model

    return _save


@pytest.fixture
def load(base, tiny_tokenizer):
    def _load(hub, *args, **kw):
        kw.setdefault("hub_repo", "me/runs")
        return Predictor.from_hub(*args, api=hub, device="cpu", lm=copy.deepcopy(base), tokenizer=tiny_tokenizer, **kw)

    return _load


def test_matches_training_evaluate(save, load, scaler, tiny_tokenizer):
    hub, model = save()
    df = _frame()
    dataset = FilmDataset(df, scaler, CFG, train=False)
    seen = []  # evaluate returns only aggregates, so take its per-film outputs from the model itself
    hook = model.register_forward_hook(lambda module, args, output: seen.append(output))
    loss, metrics = evaluate(model, dataset, scaler, tiny_tokenizer, CFG, torch.device("cpu"))  # leaves train mode
    hook.remove()
    predictor = load(hub, "t")
    predictor.model.train()  # LoRA dropout would change the output if predicting did not switch to eval
    out = predictor.predict_frame(df, batch_size=CFG.batch_size)
    assert out.shape == (10, 2, 3)
    scaled = (torch.tensor(out) - torch.tensor(scaler.mean)[:, None]) / torch.tensor(scaler.std)[:, None]
    # every film and target, also the unknown targets that the loss and metrics below never look at
    np.testing.assert_allclose(scaled.numpy(), torch.cat(seen).numpy(), atol=1e-5)
    assert pinball_loss(scaled.float(), dataset.target, dataset.mask, dataset.weight).item() / 2 == pytest.approx(loss, abs=1e-5)
    rev, sco = df["revenue_log"].notna().to_numpy(), df["score"].notna().to_numpy()
    mine = {
        "revenue": revenue_metrics(out[rev, 0], df["revenue_log"][rev].to_numpy(dtype=float)),
        "score": score_metrics(out[sco, 1], df["score"][sco].to_numpy(dtype=float), df["score_weight"][sco].to_numpy(dtype=float)),
    }
    assert mine.keys() == metrics.keys()
    for target, values in mine.items():
        assert values == pytest.approx(metrics[target], abs=1e-5)
    named = [render(ResolvedFilm.from_json(t), frozenset(CFG.drop_groups)) for t in df["resolved_json"]]
    assert not np.allclose(out, predictor.predict_texts(named), atol=1e-5)  # so the run's anonymize=True did matter


def test_drop_groups_applied(save, load):
    hub, _ = save()
    predictor = load(hub, "t")
    film, no_budget = _film(), replace(_film(), budget=None)
    shown = predictor.predict_texts([render(film, anonymize=True), render(no_budget, anonymize=True)])
    assert not np.allclose(shown[0], shown[1], atol=1e-5)  # precondition: the model does see a budget change
    np.testing.assert_array_equal(predictor.predict([film]), predictor.predict([no_budget]))
    # `hidden` comes on top of the run's drop_groups
    hidden = predictor.predict([film], hidden=frozenset({"synopsis"}))
    np.testing.assert_allclose(hidden, predictor.predict([replace(no_budget, synopsis=None)]), atol=1e-5)
    assert not np.allclose(hidden, predictor.predict([film]), atol=1e-5)


def test_order_and_batch_invariant(save, load):
    hub, _ = save()
    predictor = load(hub, "t")
    films = [_film(i) for i in range(7)]
    one = predictor.predict(films, batch_size=1)
    assert all(not np.allclose(one[i], one[j], atol=1e-4) for i in range(7) for j in range(i))
    for size in (3, 16):
        np.testing.assert_allclose(predictor.predict(films, batch_size=size), one, atol=1e-5)
    np.testing.assert_allclose(predictor.predict(films[::-1], batch_size=3), one[::-1], atol=1e-5)
    assert predictor.predict([]).shape == (0, 2, 3)


def test_config_comes_from_checkpoint(save, base, tiny_tokenizer, tmp_path, monkeypatch):
    # drop_groups and anonymize differ from CFG, so settings fixed in the code would not match this run either
    cfg = replace(
        CFG, run_name="final", hub_repo=TrainConfig.__dataclass_fields__["hub_repo"].default,
        drop_groups=("synopsis",), anonymize=False,
    )
    hub, _ = save(cfg)
    local = tmp_path / "configs" / "train" / "final.yaml"
    local.parent.mkdir(parents=True)
    local.write_text(yaml.safe_dump({**asdict(cfg), "drop_groups": ["budget"], "lora_r": 8, "anonymize": True}), encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    # run "final", kind "best" and the hub repo all by default
    predictor = Predictor.from_hub(api=hub, device="cpu", lm=base, tokenizer=tiny_tokenizer)
    assert predictor.cfg == cfg
    assert "runs/final/best/train_config.yaml" in hub.downloads
    # and the films are rendered with those settings
    film = _film()
    right, named_wrong, drop_wrong = predictor.predict_texts([
        render(film, frozenset({"synopsis"}), anonymize=False),
        render(film, frozenset({"synopsis"}), anonymize=True),
        render(film, frozenset({"budget"}), anonymize=False),
    ])
    assert not np.allclose(right, named_wrong, atol=1e-4) and not np.allclose(right, drop_wrong, atol=1e-4)
    np.testing.assert_allclose(predictor.predict([film])[0], right, atol=1e-5)


def test_uncalibrated_when_no_calibration_file(save, load):
    hub, _ = save()
    predictor = load(hub, "t")
    assert predictor.calibration is None and predictor.model_version == "t@step10"
    films = [_film(0), _film(1)]
    np.testing.assert_array_equal(predictor.predict(films), predictor.predict(films, calibrated=False))


class _ModelRepoHub(FakeHub):
    """Holds only the model repo me/runs: asked about any other repo or repo type, it has nothing."""

    def repo_exists(self, repo_id, repo_type=None):
        return (repo_id, repo_type) == ("me/runs", "model")

    def hf_hub_download(self, repo_id, filename, repo_type=None, local_dir=None):
        assert self.repo_exists(repo_id, repo_type), f"{filename} asked of the {repo_type} repo {repo_id}"
        return super().hf_hub_download(repo_id, filename, repo_type, local_dir)


def test_calibration_file_is_loaded_and_applied(save, load):
    hub, _ = save(hub=_ModelRepoHub())
    cal = Calibration(revenue_width=0.5, score_width=0.25, n_revenue=3, n_score=4, alpha=0.2, run_name="t")
    df = _frame(3)
    raw = load(hub, "t").predict_frame(df)
    hub.files["runs/t/calibration.json"] = cal.to_json().encode()
    predictor = load(hub, "t")
    assert predictor.calibration == cal
    out = predictor.predict_frame(df)
    assert not np.allclose(out, raw, atol=1e-3)
    np.testing.assert_allclose(out, apply(raw, cal), atol=1e-5)
    np.testing.assert_array_equal(predictor.predict_frame(df, calibrated=False), raw)
    texts = [render(ResolvedFilm.from_json(t), frozenset(CFG.drop_groups), anonymize=CFG.anonymize) for t in df["resolved_json"]]
    np.testing.assert_array_equal(predictor.predict_texts(texts), raw)


def test_unreadable_calibration_file_is_refused(save, load):
    hub, _ = save()
    hub.files["runs/t/calibration.json"] = b"{}"  # refused, not silently ignored (that would predict uncalibrated)
    with pytest.raises(TypeError, match="revenue_width"):
        load(hub, "t")


def test_calibration_of_another_run_is_refused(save, load):
    hub, _ = save()
    other = Calibration(revenue_width=0.5, score_width=0.25, n_revenue=3, n_score=4, alpha=0.2, run_name="other")
    hub.files["runs/t/calibration.json"] = other.to_json().encode()
    with pytest.raises(ValueError, match="other"):
        load(hub, "t")


def test_checkpoint_of_another_run_is_refused(save, load):
    hub, _ = save()
    for name in [n for n in hub.files if n.startswith("runs/t/")]:
        hub.files[name.replace("runs/t/", "runs/copy/")] = hub.files[name]
    with pytest.raises(ValueError, match="copy"):
        load(hub, "copy")


def test_hub_repo_argument_overrides_the_saved_one(save, load):
    hub, _ = save()  # the saved config says me/runs
    assert load(hub, "t", hub_repo="me/other").cfg.hub_repo == "me/other"


@pytest.mark.parametrize("missing", ["train_config.yaml", "state.json"])
def test_missing_checkpoint_is_a_clear_error(save, load, missing):
    hub, _ = save()
    del hub.files[f"runs/t/best/{missing}"]
    with pytest.raises(FileNotFoundError, match="runs/t/best"):
        load(hub, "t")

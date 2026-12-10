"""The one inference entry point: a trained run from the Hub, predicting in original units.

    predictor = Predictor.from_hub("final")
    predictor.predict(films)  # (N, 2, 3): revenue_log and score, each p10/p50/p90

The settings are the run's own saved train_config.yaml (never a local config file), so films are rendered with that run's
drop_groups and anonymize, and nothing is hidden at random.
"""

from __future__ import annotations

import tempfile
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from llm_movies.calibrate.cqr import Calibration, apply
from llm_movies.data import hub_store
from llm_movies.model.checkpoint import load_checkpoint
from llm_movies.model.config import TrainConfig, load_train_config
from llm_movies.model.data import Collator, TargetScaler
from llm_movies.model.predictor import MoviePredictor
from llm_movies.model.train import _autocast
from llm_movies.prompt.render import render
from llm_movies.prompt.resolve import ResolvedFilm


class Predictor:
    def __init__(
        self, cfg: TrainConfig, model: MoviePredictor, scaler: TargetScaler, tokenizer, device: torch.device, model_version: str
    ):
        self.cfg, self.model, self.scaler, self.tokenizer = cfg, model, scaler, tokenizer
        self.device, self.model_version = device, model_version
        self.calibration: Calibration | None = None
        self.collate = Collator(tokenizer, cfg.max_len)

    @classmethod
    def from_hub(
        cls,
        run_name: str = "final",
        kind: str = "best",
        *,
        api=None,
        device=None,
        lm=None,
        tokenizer=None,
        hub_repo: str = TrainConfig.hub_repo,
    ) -> Predictor:
        """`lm` is the base model and `tokenizer` its tokenizer; both default to the run's `base_model`."""
        api = api or hub_store.make_api()
        folder = f"runs/{run_name}/{kind}"
        missing = f"no complete checkpoint at {folder} in {hub_repo}"
        if not hub_store.has_file(hub_repo, f"{folder}/train_config.yaml", api=api, repo_type="model"):
            raise FileNotFoundError(missing)
        with tempfile.TemporaryDirectory() as tmp:
            path = hub_store.download_file(hub_repo, f"{folder}/train_config.yaml", Path(tmp), api=api, repo_type="model")
            cfg = replace(load_train_config(path), hub_repo=hub_repo)  # weights from the repo the config came from
            if cfg.run_name != run_name:
                raise ValueError(f"{folder} holds the config of run {cfg.run_name!r}, not of {run_name!r}")
            calibration, name = None, f"runs/{run_name}/calibration.json"
            if hub_store.has_file(hub_repo, name, api=api, repo_type="model"):
                path = hub_store.download_file(hub_repo, name, Path(tmp), api=api, repo_type="model")
                calibration = Calibration.from_json(path.read_text(encoding="utf-8"))
                if calibration.run_name != run_name:
                    raise ValueError(f"{name} was fitted for run {calibration.run_name!r}, not for {run_name!r}")
        device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        loaded = load_checkpoint(cfg, kind, api, lm, device)
        if loaded is None:
            raise FileNotFoundError(missing)
        model, scaler, state = loaded
        if tokenizer is None:
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(cfg.base_model)
        predictor = cls(cfg, model, scaler, tokenizer, device, f"{run_name}@step{state['step']}")
        predictor.calibration = calibration
        return predictor

    def predict(
        self, films: list[ResolvedFilm], *, hidden: frozenset[str] = frozenset(), calibrated: bool = True, batch_size: int = 16
    ) -> np.ndarray:
        """(N, 2, 3) in original units. `hidden` comes on top of the run's drop_groups. `calibrated` widens p10/p90 by the
        run's conformal widths; it changes nothing while `calibration` is None."""
        groups = frozenset(self.cfg.drop_groups) | hidden
        raw = self.predict_texts([render(f, groups, anonymize=self.cfg.anonymize) for f in films], batch_size)
        return apply(raw, self.calibration) if calibrated and self.calibration is not None else raw

    @torch.no_grad()
    def predict_texts(self, texts: list[str], batch_size: int = 16) -> np.ndarray:
        """Uncalibrated (N, 2, 3) for already rendered texts."""
        if not texts:
            return np.empty((0, 2, 3), dtype=np.float32)
        self.model.eval()  # the model may have been left in train mode, e.g. by train.evaluate
        unused = {"target": torch.zeros(2), "mask": torch.zeros(2, dtype=torch.bool), "weight": torch.zeros(2)}
        preds = []
        for i in range(0, len(texts), batch_size):
            b = self.collate([{"text": t, **unused} for t in texts[i : i + batch_size]])
            with _autocast(self.device):
                preds.append(self.model(b["input_ids"].to(self.device), b["attention_mask"].to(self.device)).float().cpu())
        return self.scaler.inverse(torch.cat(preds)).numpy()

    def predict_frame(self, df: pd.DataFrame, **kw) -> np.ndarray:
        return self.predict([ResolvedFilm.from_json(t) for t in df["resolved_json"]], **kw)

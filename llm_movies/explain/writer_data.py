"""Training data for the writer model: train films with their prediction and measured effects, and the template paragraph.

    python -m llm_movies.explain.writer_data --run final --n 5000 [--data DIR] [--push] [--out DIR] [--batch-films 4]

writer.parquet (tmdb_id, prompt, paragraph, seed) and neutral.json (the neutral values, fitted on every train film) are
written under --out. With --push they go to writer/writer.parquet in the data repo and runs/<run>/neutral.json in the
model repo. The run must be calibrated; locked.parquet is never read.
"""

from __future__ import annotations

import argparse
import math
import tempfile
import time
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from llm_movies.data import hub_store
from llm_movies.data.export import FILMS_FILE
from llm_movies.explain.effects import Effect, measure_many, top
from llm_movies.explain.faithfulness import check
from llm_movies.explain.neutral import NeutralValues
from llm_movies.explain.templates import format_points, format_x, template_paragraph
from llm_movies.model.config import TrainConfig
from llm_movies.prompt.render import money
from llm_movies.prompt.resolve import ResolvedFilm

if TYPE_CHECKING:
    from llm_movies.inference.predictor import Predictor  # imported lazily in run, as in calibrate.cqr

OUT = Path("build/writer")
CHUNK = 200  # films per progress line
MAX_DROPPED = 0.01  # share of template paragraphs allowed to fail the checker


def writer_prompt(pred: np.ndarray, effects: list[Effect]) -> str:
    """What the writer model reads: `pred` is the calibrated (2, 3), only the top effects of each target are listed."""
    revenue, score = pred.tolist()
    lines = [
        "Revenue: " + " / ".join(money(math.exp(v)) for v in revenue),
        "Score: " + " / ".join(f"{v:.1f}" for v in score),
    ]
    for target, size in (("revenue", lambda e: format_x(e.revenue_x)), ("score", lambda e: format_points(e.score_delta))):
        for direction, listed in zip(("up", "down"), top(effects, target), strict=True):
            items = "; ".join(f"{e.group} {size(e)}" for e in listed)
            lines.append(f"{target.title()} {direction}: {items or 'none'}")
    return "\n".join([*lines, "Paragraph:"])


def build_writer_dataset(
    predictor: Predictor, df: pd.DataFrame, nv: NeutralValues, n: int = 5000, seed: int = 0, batch_films: int = 4
) -> pd.DataFrame:
    """`n` train films sampled with `seed` (all of them if there are fewer). A template paragraph that fails the checker
    is dropped; more than MAX_DROPPED of them raises."""
    rows = df[df["split"] == "train"]
    rows = rows.sample(n=min(n, len(rows)), random_state=seed)
    out, dropped = [], []
    for start in range(0, len(rows), CHUNK):
        chunk = rows.iloc[start : start + CHUNK]
        films = [ResolvedFilm.from_json(t) for t in chunk["resolved_json"]]
        measured = measure_many(predictor, films, nv, batch_films)
        for i, (tmdb_id, (pred, effects)) in enumerate(zip(chunk["tmdb_id"], measured, strict=True), start=start):
            paragraph = template_paragraph(pred, effects, seed=i)  # i varies the phrasing from film to film
            result = check(paragraph, pred, effects)
            if result.ok:
                out.append((tmdb_id, writer_prompt(pred, effects), paragraph, i))
            else:
                dropped.append((tmdb_id, result.problems))
        print(f"{start + len(chunk)}/{len(rows)} films", flush=True)
    print(f"dropped {len(dropped)} of {len(rows)} paragraphs that fail the checker")
    for tmdb_id, problems in dropped[:3]:
        print(f"  film {tmdb_id}: {problems}")
    if len(dropped) > MAX_DROPPED * len(rows):
        raise ValueError(f"{len(dropped)} of {len(rows)} template paragraphs fail the checker, more than {MAX_DROPPED:.0%}")
    return pd.DataFrame(out, columns=["tmdb_id", "prompt", "paragraph", "seed"])


def run(
    run_name: str = "final",
    data: Path | None = None,
    *,
    n: int = 5000,
    out: Path = OUT,
    push: bool = False,
    batch_films: int = 4,
    api=None,
    lm=None,
    tokenizer=None,
    device=None,
    hub_repo: str = TrainConfig.hub_repo,
) -> None:
    """`data` is films.parquet or its folder (default: downloaded)."""
    from llm_movies.inference.predictor import Predictor

    started = time.perf_counter()
    api = api or hub_store.make_api()
    predictor = Predictor.from_hub(run_name, api=api, lm=lm, tokenizer=tokenizer, device=device, hub_repo=hub_repo)
    if predictor.calibration is None:
        raise ValueError(f"run {run_name!r} has no calibration.json: run llm_movies.calibrate.cqr first")
    with tempfile.TemporaryDirectory() as tmp:
        if data is None:  # only films.parquet; the locked file is never fetched
            path = hub_store.download_file(predictor.cfg.data_repo, FILMS_FILE, Path(tmp), api=api)
        else:
            path = Path(data) / FILMS_FILE if Path(data).is_dir() else Path(data)
        df = pd.read_parquet(path)
    nv = NeutralValues.fit(df)  # on every train film, not only the sampled ones
    dataset = build_writer_dataset(predictor, df, nv, n, batch_films=batch_films)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    parquet, neutral = out / "writer.parquet", out / "neutral.json"
    dataset.to_parquet(parquet, index=False)
    neutral.write_text(nv.to_json(), encoding="utf-8", newline="\n")
    print(f"wrote {len(dataset)} rows to {parquet} and the neutral values to {neutral}")
    if push:
        uploads = (
            ("writer/writer.parquet", parquet, predictor.cfg.data_repo, "dataset"),
            (f"runs/{run_name}/neutral.json", neutral, predictor.cfg.hub_repo, "model"),
        )
        for name, source, repo, repo_type in uploads:
            hub_store.upload_files({name: source}, repo, api=api, message=f"{run_name} writer data", repo_type=repo_type)
            print(f"uploaded {name} to {repo}")
    print(f"total {time.perf_counter() - started:.0f} s")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build the writer model's training data from train films.")
    parser.add_argument("--run", default="final", help="run name on the model repo")
    parser.add_argument("--n", type=int, default=5000, help="number of train films")
    parser.add_argument("--data", type=Path, help="folder with films.parquet (default: downloaded from the run's data_repo)")
    parser.add_argument("--push", action="store_true", help="upload writer.parquet and neutral.json to the Hub")
    parser.add_argument("--out", type=Path, default=OUT, help="local folder for both files")
    parser.add_argument("--batch-films", type=int, default=4, help="films per forward batch")
    args = parser.parse_args(argv)
    run(args.run, args.data, n=args.n, push=args.push, out=args.out, batch_films=args.batch_films)


if __name__ == "__main__":
    main()

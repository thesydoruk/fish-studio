#!/usr/bin/env python3
"""Run the server's own text preparation over a corpus of TTS lines.

A change to stress marking or number expansion is judged on real lines, not on
the handful a unit test names: run this before and after the change and hand
both files to ``diff_text_prep.py``. Every line goes through
``prepare_synthesis_text`` with the settings of the given ``.env``, the call the
server makes for a synthesis request.

Input is JSONL, one ``{"id": ..., "t": "<text sent to /v1/synthesize>"}`` per
line; the corpus itself stays outside the repository. Output keeps the order:
``{"id", "s": prepared text}``, plus ``"n"`` (the text after number expansion)
when the line had digits and ``"err"`` when preparation raised.

Stanza is the cost. Called per line on CPU it is bound by memory bandwidth, and
ten single-thread workers together manage about fifteen lines a second. Here
each worker collects the strings the stress pass would parse, parses them in
one batch and replays the batch, which gives about two hundred lines a second
with byte-identical output; ``--batch 1`` is the plain per-line path to check
that against.

    python scripts/audit_text_prep.py lines.jsonl after.jsonl.gz --workers 10
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
import time
from multiprocessing import get_context
from pathlib import Path
from typing import IO

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def _open(path: str, mode: str) -> IO[str]:
    if path.endswith(".gz"):
        return gzip.open(path, mode + "t", encoding="utf-8")
    return open(path, mode, encoding="utf-8")


class _EmptyDoc:
    def iter_tokens(self):
        return iter(())


class _BatchedPipeline:
    """Stands in for the Stanza pipeline: collect, parse once, replay."""

    def __init__(self, real) -> None:
        self.real = real
        self.collect: list[str] | None = None
        self.cache: dict[str, object] = {}

    def __call__(self, text):
        if self.collect is not None:
            self.collect.append(text)
            return _EmptyDoc()
        doc = self.cache.get(text)
        # A string the collect pass did not see still gets the real call.
        return self.real(text) if doc is None else doc

    def parse_batch(self, texts: list[str]) -> None:
        import stanza

        unique = list(dict.fromkeys(texts))
        self.cache = {}
        if unique:
            docs = self.real([stanza.Document([], text=text) for text in unique])
            self.cache = dict(zip(unique, docs, strict=True))


class _Worker:
    def __init__(self, env_path: str, batched: bool) -> None:
        from fish_studio import stress as stress_module
        from fish_studio.config import load_config

        project = load_config(env_path)
        self.stress = project.stress
        self.language = project.inference.language
        self.pipeline: _BatchedPipeline | None = None
        if batched and self.stress.enabled:
            stressifier = stress_module._stressifier(
                self.stress.on_ambiguity, self.stress.disambiguation, self.stress.prefer_cpu
            )
            if getattr(stressifier, "nlp", None) is not None:
                self.pipeline = _BatchedPipeline(stressifier.nlp)
                stressifier.nlp = self.pipeline

    def prepare(self, row: dict) -> dict:
        from fish_studio.textnorm import prepare_synthesis_text
        from fish_studio.textnorm.expand_uk_numbers import expand_uk_numbers, should_expand_numbers

        text = str(row["t"])
        out: dict = {"id": row["id"]}
        try:
            if should_expand_numbers(self.language) and any(ch.isdigit() for ch in text):
                out["n"] = expand_uk_numbers(text.strip())
            out["s"] = prepare_synthesis_text(text, language=self.language, stress=self.stress)
        except Exception as exc:  # noqa: BLE001 - a line that breaks preparation is a finding
            out["err"] = f"{type(exc).__name__}: {exc}"
        return out

    def run(self, rows: list[dict]) -> list[dict]:
        if self.pipeline is not None:
            self.pipeline.collect = []
            for row in rows:
                self.prepare(row)
            wanted, self.pipeline.collect = self.pipeline.collect, None
            self.pipeline.parse_batch(wanted)
        return [self.prepare(row) for row in rows]


_WORKER: _Worker | None = None


def _init_worker(env_path: str, batched: bool) -> None:
    global _WORKER
    try:
        import torch

        torch.set_num_threads(1)
    except ImportError:
        pass
    _WORKER = _Worker(env_path, batched)


def _run_chunk(rows: list[dict]) -> list[dict]:
    assert _WORKER is not None
    return _WORKER.run(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("lines", help="JSONL (or .gz) of {id, t}")
    parser.add_argument("output", help="JSONL (or .gz) of {id, s[, n][, err]}")
    parser.add_argument(
        "-c", "--config", default=".env", help="Project .env with STRESS_* settings"
    )
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument(
        "--batch", type=int, default=200, help="Lines per Stanza batch; 1 = per line"
    )
    parser.add_argument("--limit", type=int, default=0, help="Only the first N lines")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with _open(args.lines, "r") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    if args.limit:
        rows = rows[: args.limit]
    size = max(args.batch, 1)
    chunks = [rows[at : at + size] for at in range(0, len(rows), size)]

    # One thread per worker: more only makes the workers fight over memory bandwidth.
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[name] = "1"
    started = time.monotonic()
    done = errors = 0
    init_args = (args.config, args.batch > 1)
    with (
        _open(args.output, "w") as out,
        get_context("spawn").Pool(
            max(args.workers, 1), initializer=_init_worker, initargs=init_args
        ) as pool,
    ):
        for index, results in enumerate(pool.imap(_run_chunk, chunks), start=1):
            for result in results:
                errors += "err" in result
                out.write(json.dumps(result, ensure_ascii=False) + "\n")
            done += len(results)
            if index % 50 == 0 or index == len(chunks):
                rate = done / max(time.monotonic() - started, 1e-9)
                print(f"[audit] {done}/{len(rows)} lines, {rate:.0f}/s", flush=True)
    print(f"[done] {done} lines, {errors} errors, {time.monotonic() - started:.0f}s")


if __name__ == "__main__":
    main()

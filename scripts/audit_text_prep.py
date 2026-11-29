#!/usr/bin/env python3
"""Run the server's own text preparation over a corpus of TTS lines.

A change to stress marking or number expansion is judged on real lines, not on
the handful a unit test names: run this before and after the change and hand
both files to ``diff_text_prep.py``. Every line goes through
``prepare_synthesis_text`` with the settings of the given ``.env``, the call the
server makes for a synthesis request.

Input is JSONL, one ``{"id": ..., "t": "<text sent to /v1/synthesize>"}`` per
line, with an optional ``"src"`` (the line's original, sent as ``source_text``);
the corpus itself stays outside the repository. Output keeps the order:
``{"id", "s": prepared text}``, plus ``"n"`` (the text after number expansion)
when the line had digits and ``"err"`` when preparation raised.

Stanza is the cost. Called per line on CPU, ten single-thread workers together
manage about fifteen lines a second. Here each worker collects the strings the
stress pass would parse, parses them in one batch and replays the batch, which
gives about two hundred lines a second with byte-identical output; ``--batch 1``
is the plain per-line path to check that against. More workers do not help: ten
alone and ten next to twenty more both end at about 210 lines a second on a
32-thread machine.

What does help is not parsing twice. A parse depends on the text alone, not on
the code under test, so ``--parses FILE`` keeps every parse by line id. The
first run fills the file at the speed above; later runs read it, ask Stanza only
about lines whose text has changed, never load the model otherwise, and scale
with the processor.

    python scripts/audit_text_prep.py lines.jsonl after.jsonl.gz --parses parses.jsonl.gz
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

# What the stress pass reads from a Stanza token.
_PARSE_KEYS = ("text", "upos", "feats")


def _open(path: str, mode: str) -> IO[str]:
    if path.endswith(".gz"):
        return gzip.open(path, mode + "t", encoding="utf-8")
    return open(path, mode, encoding="utf-8")


class _Token:
    """A Stanza token reduced to what the stress pass reads."""

    __slots__ = ("start_char", "end_char", "_parse")

    def __init__(self, start: int, end: int, parse: dict) -> None:
        self.start_char = start
        self.end_char = end
        self._parse = parse

    def to_dict(self) -> list[dict]:
        return [self._parse]


class _Doc:
    def __init__(self, tokens: list) -> None:
        self.tokens = tokens

    def iter_tokens(self):
        return (_Token(start, end, parse) for start, end, parse in self.tokens)


def _reduce(doc) -> list:
    """A Stanza document as ``[[start, end, {text, upos, feats}], ...]``, ready for JSON."""
    tokens = []
    for token in doc.iter_tokens():
        full = token.to_dict()[0]
        tokens.append(
            [
                token.start_char,
                token.end_char,
                {key: full[key] for key in _PARSE_KEYS if key in full},
            ]
        )
    return tokens


class _LazyStanza:
    """Builds the Stanza pipeline on the first text that really needs parsing."""

    def __init__(self, create) -> None:
        self._create = create
        self._real = None

    def __call__(self, argument):
        if self._real is None:
            self._real = self._create()
        return self._real(argument)


class _BatchedPipeline:
    """Stands in for the Stanza pipeline: collect, parse what is new in one batch, replay."""

    def __init__(self, real) -> None:
        self.real = real
        self.collect: list[str] | None = None
        self.cache: dict[str, list] = {}

    def __call__(self, text):
        if self.collect is not None:
            self.collect.append(text)
            return _Doc([])
        tokens = self.cache.get(text)
        if tokens is None:
            # A string the collect pass did not see still gets the real call.
            tokens = self.cache[text] = _reduce(self.real(text))
        return _Doc(tokens)

    def parse_batch(self, texts: list[str], known: dict[str, list]) -> None:
        import stanza

        unique = list(dict.fromkeys(texts))
        self.cache = {text: known[text] for text in unique if text in known}
        new = [text for text in unique if text not in known]
        if new:
            docs = self.real([stanza.Document([], text=text) for text in new])
            for text, doc in zip(new, docs, strict=True):
                self.cache[text] = _reduce(doc)


class _Worker:
    def __init__(self, env_path: str, batched: bool) -> None:
        from fish_studio import stress as stress_module
        from fish_studio.config import load_config

        project = load_config(env_path)
        self.stress = project.stress
        self.language = project.inference.language
        self.pipeline: _BatchedPipeline | None = None
        if batched and self.stress.enabled and self.stress.disambiguation == "stanza":
            import ukrainian_word_stress.stressify_ as library

            if self.stress.prefer_cpu:
                stress_module._install_cpu_stanza_pipeline()
            create = library._create_stanza_pipeline
            library._create_stanza_pipeline = lambda: _LazyStanza(create)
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
            out["s"] = prepare_synthesis_text(
                text, language=self.language, stress=self.stress, source_text=row.get("src")
            )
        except Exception as exc:  # noqa: BLE001 - a line that breaks preparation is a finding
            out["err"] = f"{type(exc).__name__}: {exc}"
        return out

    def run(self, rows: list[dict], stored: list[str | None]) -> tuple[list[dict], dict]:
        """Prepared rows, and the parses to store for the rows whose texts were new."""
        fresh: dict = {}
        if self.pipeline is not None:
            known: dict[str, list] = {}
            for line in stored:
                if line:
                    known.update(json.loads(line))
            asked: list[list[str]] = []
            for row in rows:
                self.pipeline.collect = []
                self.prepare(row)
                asked.append(self.pipeline.collect)
            self.pipeline.collect = None
            self.pipeline.parse_batch([text for texts in asked for text in texts], known)
            for row, texts in zip(rows, asked, strict=True):
                if any(text not in known for text in texts):
                    parses = {text: self.pipeline.cache[text] for text in texts}
                    fresh[row["id"]] = json.dumps(parses, ensure_ascii=False)
        return [self.prepare(row) for row in rows], fresh


_WORKER: _Worker | None = None


def _init_worker(env_path: str, batched: bool) -> None:
    global _WORKER
    try:
        import torch

        torch.set_num_threads(1)
    except ImportError:
        pass
    _WORKER = _Worker(env_path, batched)


def _run_chunk(chunk: tuple[list[dict], list[str | None]]) -> tuple[list[dict], dict]:
    assert _WORKER is not None
    return _WORKER.run(*chunk)


def _load_parses(path: str) -> dict:
    """Line id → JSON of ``{parsed text: tokens}``, kept as text until a worker needs it."""
    parses: dict = {}
    if path and Path(path).is_file():
        with _open(path, "r") as handle:
            for line in handle:
                key, _, value = line.rstrip("\n").partition("\t")
                parses[json.loads(key)] = value
    return parses


def _save_parses(path: str, parses: dict) -> None:
    # The same extension, so that a .gz is written as one.
    partial = str(Path(path).with_name("part-" + Path(path).name))
    with _open(partial, "w") as handle:
        for key, value in parses.items():
            handle.write(f"{json.dumps(key)}\t{value}\n")
    os.replace(partial, path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("lines", help="JSONL (or .gz) of {id, t}")
    parser.add_argument("output", help="JSONL (or .gz) of {id, s[, n][, err]}")
    parser.add_argument(
        "-c", "--config", default=".env", help="Project .env with STRESS_* settings"
    )
    parser.add_argument(
        "--parses", default="", help="File of Stanza parses by line id: read, then updated"
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=0,
        help="Processes; 0 = one per CPU thread when most parses are stored, ten otherwise",
    )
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
    parses = _load_parses(args.parses)
    stored = sum(1 for row in rows if row["id"] in parses)
    # Stanza gains nothing past ten processes; plain Python gains from every thread.
    mostly_stored = stored >= 0.9 * len(rows)
    workers = args.workers or ((os.cpu_count() or 1) if mostly_stored else 10)
    print(f"[audit] {len(rows)} lines, parses stored for {stored}, {workers} workers", flush=True)
    chunks = [
        (rows[at : at + size], [parses.get(row["id"]) for row in rows[at : at + size]])
        for at in range(0, len(rows), size)
    ]

    # One thread per worker: more only makes the workers fight over memory bandwidth.
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[name] = "1"
    started = time.monotonic()
    done = errors = added = 0
    init_args = (args.config, args.batch > 1)
    with (
        _open(args.output, "w") as out,
        get_context("spawn").Pool(workers, initializer=_init_worker, initargs=init_args) as pool,
    ):
        for index, (results, fresh) in enumerate(pool.imap(_run_chunk, chunks), start=1):
            for result in results:
                errors += "err" in result
                out.write(json.dumps(result, ensure_ascii=False) + "\n")
            parses.update(fresh)
            added += len(fresh)
            done += len(results)
            if index % 50 == 0 or index == len(chunks):
                rate = done / max(time.monotonic() - started, 1e-9)
                print(f"[audit] {done}/{len(rows)} lines, {rate:.0f}/s", flush=True)
    if args.parses and added:
        _save_parses(args.parses, parses)
    print(
        f"[done] {done} lines, {errors} errors, {added} lines parsed anew, "
        f"{time.monotonic() - started:.0f}s"
    )


if __name__ == "__main__":
    main()

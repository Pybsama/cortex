"""The bench run again, model by model: the `memory-bench` workflow, monthly and by hand.

    python -m cortex_memory.bench plan [--models "NAME …"] [--repository REPO]
    python -m cortex_memory.bench follow --model NAME --json FILE
    python -m cortex_memory.bench follow --repository REPO [--revision …] [--file …] [--pooling …] --json FILE
    python -m cortex_memory.bench table FILE … [--reference FILE] [--record FILE]

A machine's seconds say little about another's, and a CI runner changes from one run to the next. Each
run therefore times the default model beside the measured one, on the same machine and the same
chunks, before and after it: the ratio is what is followed.

A model of Hugging Face is tried with no change to the code, when its repository holds an ONNX file:
`follow --repository` reads what the engine needs, and prints the entry to add to `MODELS`.
"""

from __future__ import annotations

import json
import os
import platform
import re
import statistics
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence

from . import sweep
from .gold import load_gold
from .corpus import load_corpus
from .models import chunk_corpus
from .run import by_bucket

FRENCH, ENGLISH = "Qdrant/bm25@french", "Qdrant/bm25@english"
DEFAULT = sweep.GRANITE
WINDOWS = dict(reversed(sweep.DENSE))                       # a model's first window in DENSE: the one it is used at
SHORTLIST = (sweep.GRANITE, sweep.BEKKO, sweep.VOYAGE, sweep.E5)
SETUPS = (("dense", ""), ("french", FRENCH), ("english", ENGLISH))

SAMPLE, ASKED = 96, 24                                      # the chunks and the questions timed
#: What the table points at: a move of recall@10 worth four questions of the gold set, a time ratio
#: half as large again. They ask for a look, and fail nothing.
RECALL_MOVE, TIME_MOVE = 0.03, 1.5


class FollowError(Exception):
    """A request the bench cannot run: its message says what to change."""


# -- what to run ---------------------------------------------------------------------------------

def plan(names: Sequence[str] = (), repository: str = "") -> List[Dict[str, str]]:
    """The jobs of a run: the models asked for, and always the default, which the others are read against."""
    known = list(WINDOWS)
    if list(names) == ["all"]:
        names = known
    unknown = [n for n in names if n not in known]
    if unknown:
        raise FollowError(f"{', '.join(unknown)}: not among the local models — {', '.join(sorted(known))}. "
                          "Another model of Hugging Face goes by its repository")
    wanted = list(names) or ([] if repository else list(SHORTLIST))
    jobs = [{"model": n, "repository": ""} for n in dict.fromkeys([DEFAULT, *wanted])]
    if repository:
        if repository in known:
            raise FollowError(f"{repository} is one of the local models: name it as a model")
        jobs.append({"model": repository, "repository": repository})
    return [dict(job, slug=re.sub(r"[^A-Za-z0-9.-]+", "--", job["model"])) for job in jobs]


def candidate(repository: str, *, revision: str = "", file: str = "onnx/model.onnx", pooling: str = "MEAN",
              window: int = 512, query_prefix: str = "", document_prefix: str = "", api=None):
    """The engine's description of a model it does not know, read from its repository."""
    from ..embedders import ModelSpec
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", repository):
        raise FollowError(f"{repository!r}: a repository of Hugging Face is written `owner/name`")
    if api is None:
        from huggingface_hub import HfApi
        api = HfApi()
    info = api.model_info(repository, revision=revision or None)
    held = [s.rfilename for s in info.siblings]
    if file not in held:
        found = sorted(n for n in held if n.endswith(".onnx"))
        raise FollowError(f"{repository} has no {file}: " + (f"it has {', '.join(found)}" if found else
                          "it has no ONNX file, which the engine needs — look for a conversion of it"))
    data = sorted(n for n in held if n != file and re.fullmatch(re.escape(file) + r"[._]data([._-]?\d+)?", n))
    return ModelSpec(repository, window, window, query_prefix, document_prefix, repo=repository,
                     revision=info.sha, files=(file, *data), pooling=pooling, dimension=1)


# -- one model -----------------------------------------------------------------------------------

def _timed(embedder, texts: Sequence[str], questions: Sequence[str]) -> Dict[str, float]:
    step = max(1, len(texts) // SAMPLE)
    sample = list(texts)[::step][:SAMPLE]                   # spread over the corpus, long and short alike
    start = time.perf_counter()
    embedder.embed_documents(sample)
    chunk = (time.perf_counter() - start) / len(sample)
    asked = []
    for q in list(questions)[:ASKED]:
        start = time.perf_counter()
        embedder.embed_query(q)
        asked.append((time.perf_counter() - start) * 1000)
    return {"index_s": chunk * len(texts), "query_ms": statistics.median(asked)}


def ratios(before: Mapping[str, float], timed: Mapping[str, float], after: Mapping[str, float]) -> Dict[str, float]:
    return {k: timed[k] / ((before[k] + after[k]) / 2) for k in ("index_s", "query_ms")}


def machine() -> Dict[str, object]:
    import importlib.metadata as md
    cpu = platform.processor() or platform.machine()
    try:
        cpu = next(l.split(":", 1)[1].strip() for l in Path("/proc/cpuinfo").read_text().splitlines()
                   if l.startswith("model name"))
    except (OSError, StopIteration):
        pass
    return {"cpu": cpu, "cores": os.cpu_count(),
            **{p: md.version(p) for p in ("fastembed", "onnxruntime", "qdrant-client")}}


def follow(root: Path, model: str, window: int, *, holdout: bool = False, cache: Optional[str] = None,
           log=print) -> dict:
    from ..embedders import FastEmbedDense
    from .__main__ import baselines
    name = "holdout.jsonl" if holdout else "gold.jsonl"
    sections = load_corpus(root)
    questions = load_gold(root / "memory" / "bench" / name)
    asked = [q.question for q in questions]
    reference = FastEmbedDense(DEFAULT, window=WINDOWS[DEFAULT], cache_dir=cache)
    reference_texts = chunk_corpus(reference, sections).texts
    embedder = FastEmbedDense(model, window=window, cache_dir=cache)
    texts = chunk_corpus(embedder, sections).texts
    reference.embed_documents(reference_texts[:8])          # warm: the first call pays for the threads
    embedder.embed_documents(texts[:8])
    before = _timed(reference, reference_texts, asked)
    timed = _timed(embedder, texts, asked)
    after = _timed(reference, reference_texts, asked)
    ratio = ratios(before, timed, after)
    log(f"{model}: {ratio['index_s']:.2f} times the default's indexing, {ratio['query_ms']:.2f} its question")
    dimension = embedder.dimension
    del embedder, reference
    results = sweep.run(sections, questions, cache=cache, log=log, dense=((model, window),),
                        sparse=(FRENCH, ENGLISH))
    groups = by_bucket(questions)
    bm25 = baselines(root, name)["bm25"].recall10
    setups = {}
    for key, sparse in SETUPS:
        raw = next(r for r in results.values() if (r["sparse"] or "") == sparse)
        setups[key] = {"recall10": raw["recall10"], "gate": sweep.gate(raw["recall10"], bm25, groups)["passes"],
                       "buckets": {b: statistics.mean(raw["recall10"][i] for i in ids)
                                   for b, ids in groups.items() if b != "none"}}
    return {"model": model, "window": window, "questions": name, "chunks": len(texts), "dimension": dimension,
            "time": timed, "ratio": ratio, "machine": machine(), "setups": setups}


# -- every model, in one table -------------------------------------------------------------------

def record(results: Sequence[dict], reference: Mapping[str, dict] = {}) -> dict:   # noqa: B006
    """What a later run is compared with: `memory/bench/reference.json`, which a person commits. The
    models this run did not measure keep their numbers; one the engine does not have gets none."""
    models = dict(reference.get("models", {}))
    models.update({r["model"]: {"recall10": {k: round(s["buckets"]["all"], 4) for k, s in r["setups"].items()},
                                "ratio": {k: round(v, 3) for k, v in r["ratio"].items()},
                                "versions": {k: v for k, v in r["machine"].items() if k not in ("cpu", "cores")}}
                   for r in results if "entry" not in r})
    return {"models": models}


def table(results: Sequence[dict], reference: Mapping[str, dict]) -> str:
    """The run in markdown: each model, the default first, then what moved."""
    results = sorted(results, key=lambda r: (r["model"] != DEFAULT, -r["setups"]["french"]["buckets"]["all"]))
    default = next((r for r in results if r["model"] == DEFAULT), None)
    lines = ["| Model | alone | + BM25 French | + BM25 English | fr-en, + BM25 French | gate, + BM25 French "
             "| − the default, + BM25 French | indexing | a question |", "|---|" + "---|" * 8]
    notes = []
    for r in results:
        setups, held = r["setups"], reference.get("models", {}).get(r["model"])
        against = "—"
        if default is not None and r is not default:
            ids = [i for i in default["setups"]["french"]["recall10"] if i in setups["french"]["recall10"]]
            mean, low, high = sweep.compare(default["setups"]["french"]["recall10"], setups["french"]["recall10"], ids)
            against = f"{mean:+.3f} [{low:+.3f}, {high:+.3f}]"
        lines.append(f"| {r['model']} | " + " | ".join(f"{setups[k]['buckets']['all']:.3f}" for k, _ in SETUPS)
                     + f" | {setups['french']['buckets']['fr-en']:.3f} | {'pass' if setups['french']['gate'] else 'fail'}"
                     f" | {against} | × {r['ratio']['index_s']:.2f} ({r['time']['index_s']:.0f} s)"
                     f" | × {r['ratio']['query_ms']:.2f} ({r['time']['query_ms']:.0f} ms) |")
        if held is None:
            notes.append(f"{r['model']}: no number recorded yet.")
            continue
        for k, _ in SETUPS:
            now, then = setups[k]["buckets"]["all"], held["recall10"][k]
            if abs(now - then) >= RECALL_MOVE:
                notes.append(f"**{r['model']}, {k}: recall@10 {now:.3f}, recorded at {then:.3f}.**")
        for k, what in (("index_s", "indexing"), ("query_ms", "a question")):
            now, then = r["ratio"][k], held["ratio"][k]
            if max(now / then, then / now) >= TIME_MOVE:
                notes.append(f"**{r['model']}, {what}: × {now:.2f} the default's time, recorded at × {then:.2f}.**")
    asked = {r["questions"] for r in results}
    if asked != {"gold.jsonl"}:                             # their numbers confirm a choice, and are not followed
        notes = ["The held-out questions have no recorded number to compare with."]
    lines += ["", f"Questions: {', '.join(sorted(asked))}. Recall@10; the times are told against the default "
              "model's, on the same machine.", ""]
    lines += [f"- {n}" for n in notes] or ["Nothing moved since the numbers recorded."]
    return "\n".join(lines)


# -- the commands --------------------------------------------------------------------------------

def _plan(root: Path, args) -> int:
    print(json.dumps(plan(args.models.split(), args.repository)))
    return 0


def _follow(root: Path, args) -> int:
    from ..embedders import MODELS
    if bool(args.model) == bool(args.repository):
        raise FollowError("name a model of the engine, or a repository of Hugging Face, and not both")
    if args.repository:
        plan(repository=args.repository)
        spec = candidate(args.repository, revision=args.revision, file=args.file, pooling=args.pooling,
                         window=args.window, query_prefix=args.query_prefix, document_prefix=args.document_prefix)
        MODELS[spec.name] = spec
        model, window = spec.name, spec.trained
    else:
        plan([args.model])
        model, window = args.model, WINDOWS[args.model]
    result = follow(root, model, window, holdout=args.holdout, cache=args.cache, log=lambda m: print(m, flush=True))
    if args.repository:
        entry = dict(asdict(spec), files=list(spec.files), dimension=result["dimension"])
        result["entry"] = entry
        print("The entry to add to MODELS, memory/cortex_memory/embedders.py:\n" + json.dumps(entry, indent=1))
    args.json.write_text(json.dumps(result, sort_keys=True), encoding="utf-8")
    return 0


def _table(root: Path, args) -> int:
    results = [json.loads(f.read_text(encoding="utf-8")) for f in args.results]
    held = json.loads(args.reference.read_text(encoding="utf-8")) if args.reference and args.reference.is_file() else {}
    gold = all(r["questions"] == "gold.jsonl" for r in results)      # what is recorded, and nothing else
    print(table(results, held if gold else {}))
    if args.record and gold:
        args.record.write_text(json.dumps(record(results, held), indent=1, sort_keys=True) + "\n", encoding="utf-8")
    failed = [r["model"] for r in results if r["model"] == DEFAULT and not r["setups"]["french"]["gate"]]
    if failed:
        print(f"\n**The default model, {DEFAULT}, no longer passes the gate.**")
    return 1 if failed else 0


def _safe(command):
    def run(root: Path, args) -> int:
        try:
            return command(root, args)
        except FollowError as error:
            print(f"bench: {error}", file=sys.stderr)
            return 2
    return run


COMMANDS = {"plan": _safe(_plan), "follow": _safe(_follow), "table": _safe(_table)}


def arguments(sub) -> None:
    p = sub.add_parser("plan", help="a run's jobs, as JSON")
    p.add_argument("--models", default="", help="local models, space-separated; `all`; empty for the shortlist")
    p.add_argument("--repository", default="", help="another model of Hugging Face")
    f = sub.add_parser("follow", help="one model, timed against the default")
    f.add_argument("--model", default="")
    f.add_argument("--repository", default="")
    f.add_argument("--revision", default="", help="the repository's commit; empty for its latest")
    f.add_argument("--file", default="onnx/model.onnx")
    f.add_argument("--pooling", choices=("MEAN", "CLS", "LAST_TOKEN"), default="MEAN")
    f.add_argument("--window", type=int, default=512)
    f.add_argument("--query-prefix", default="")
    f.add_argument("--document-prefix", default="")
    f.add_argument("--holdout", action="store_true")
    f.add_argument("--cache", default=os.environ.get("CORTEX_MEMORY_MODELS"))
    f.add_argument("--json", type=Path, required=True)
    t = sub.add_parser("table", help="several results in one table")
    t.add_argument("results", type=Path, nargs="+")
    t.add_argument("--reference", type=Path)
    t.add_argument("--record", type=Path, help="write the numbers a later run is compared with")

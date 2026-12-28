"""The bench run again, model by model: what it runs, how it reads another model, what it says."""

import contextlib
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "memory"))
sys.path.insert(0, str(ROOT / "core"))

from cortex_memory import embedders                                    # noqa: E402
from cortex_memory.bench import follow                                 # noqa: E402
from cortex_memory.bench.__main__ import main                          # noqa: E402
from cortex_memory.embedders import MODELS                             # noqa: E402
from cortex_memory.settings import DEFAULT_MODEL                      # noqa: E402
from cortex_memory.testing import HashEmbedder                         # noqa: E402

BUCKETS = ("fr-fr", "en-en", "fr-en", "identifiers")


class Hub:
    def __init__(self, *files):
        self.files = files

    def model_info(self, repository, revision=None):
        return types.SimpleNamespace(sha=revision or "f" * 40,
                                     siblings=[types.SimpleNamespace(rfilename=f) for f in self.files])


def result(model, recall=0.9, *, gate=True, index=1.0, query=1.0, questions="gold.jsonl"):
    ids = {f"{b}{i}": recall for b in BUCKETS for i in range(5)}
    setup = {"recall10": ids, "gate": gate, "buckets": {b: recall for b in (*BUCKETS, "all")}}
    return {"model": model, "window": 512, "questions": questions, "chunks": 10, "dimension": 4,
            "time": {"index_s": 10.0 * index, "query_ms": 5.0 * query}, "ratio": {"index_s": index, "query_ms": query},
            "machine": {"cpu": "a cpu", "cores": 4}, "setups": {k: setup for k, _ in follow.SETUPS}}


class PlanTest(unittest.TestCase):
    def models(self, *args, **kwargs):
        return [j["model"] for j in follow.plan(*args, **kwargs)]

    def test_the_default_model_is_the_engine_s_and_always_runs(self):
        self.assertEqual(follow.DEFAULT, DEFAULT_MODEL)
        self.assertEqual(self.models(), list(follow.SHORTLIST))
        self.assertEqual(self.models([follow.sweep.E5]), [DEFAULT_MODEL, follow.sweep.E5])
        self.assertEqual(self.models(repository="a/b"), [DEFAULT_MODEL, "a/b"])
        self.assertEqual(set(self.models(["all"])), set(MODELS))

    def test_a_model_the_engine_does_not_know_goes_by_its_repository(self):
        with self.assertRaisesRegex(follow.FollowError, "goes by its repository"):
            follow.plan(["a/b"])
        with self.assertRaisesRegex(follow.FollowError, "name it as a model"):
            follow.plan(repository=DEFAULT_MODEL)

    def test_a_slug_names_an_artifact(self):
        for job in follow.plan(["all"], "Owner/a_b.c"):
            self.assertRegex(job["slug"], r"^[A-Za-z0-9.-]+$")

    def test_the_command_prints_the_matrix_on_one_line(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(main(["plan", "--models=", "--repository="]), 0)
        self.assertEqual(out.getvalue().count("\n"), 1)
        self.assertEqual(len(json.loads(out.getvalue())), len(follow.SHORTLIST))


class CheckoutTest(unittest.TestCase):
    def test_the_command_runs_from_memory_with_nothing_installed(self):
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        done = subprocess.run([sys.executable, "-m", "cortex_memory.bench", "plan"], cwd=ROOT / "memory", env=env,
                              capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr)


class CandidateTest(unittest.TestCase):
    def test_the_repository_gives_the_commit_and_the_external_data(self):
        spec = follow.candidate("a/b", pooling="CLS", query_prefix="q: ", api=Hub(
            "onnx/model.onnx", "onnx/model.onnx_data", "onnx/model.onnx_data_1", "onnx/model_int8.onnx", "README.md"))
        self.assertEqual((spec.revision, spec.pooling, spec.query_prefix), ("f" * 40, "CLS", "q: "))
        self.assertEqual(spec.files, ("onnx/model.onnx", "onnx/model.onnx_data", "onnx/model.onnx_data_1"))
        self.assertEqual(follow.candidate("a/b", revision="c" * 40, api=Hub("onnx/model.onnx")).revision, "c" * 40)

    def test_a_missing_file_says_what_is_there(self):
        with self.assertRaisesRegex(follow.FollowError, "it has model.onnx"):
            follow.candidate("a/b", api=Hub("model.onnx"))
        with self.assertRaisesRegex(follow.FollowError, "no ONNX file"):
            follow.candidate("a/b", api=Hub("model.safetensors"))
        with self.assertRaisesRegex(follow.FollowError, "owner/name"):
            follow.candidate("https://huggingface.co/a/b", api=Hub())


class TimeTest(unittest.TestCase):
    def test_the_ratio_is_to_the_default_around_it(self):
        found = follow.ratios({"index_s": 1.0, "query_ms": 10.0}, {"index_s": 6.0, "query_ms": 5.0},
                              {"index_s": 3.0, "query_ms": 10.0})
        self.assertEqual(found, {"index_s": 3.0, "query_ms": 0.5})

    def test_the_times_are_of_the_whole_corpus_and_of_a_question(self):
        now = [0.0]

        def takes(seconds):
            def call(_):
                now[0] += seconds()
            return call

        asked = iter([0.5, 0.001, 0.003] + [0.002] * 100)
        embedder = types.SimpleNamespace(embed_documents=takes(lambda: 4.8), embed_query=takes(lambda: next(asked)))
        with mock.patch.object(follow.time, "perf_counter", lambda: now[0]):
            timed = follow._timed(embedder, ["a chunk"] * 960, ["a question"] * 50)
        self.assertAlmostEqual(timed["index_s"], 48.0)                 # 96 of the 960 chunks were timed
        self.assertAlmostEqual(timed["query_ms"], 2.0)
        self.assertEqual(sum(1 for _ in asked), 103 - follow.ASKED)

    def test_a_sample_spreads_over_the_corpus(self):
        seen = []
        embedder = types.SimpleNamespace(embed_documents=seen.extend, embed_query=lambda q: None)
        timed = follow._timed(embedder, [str(i) for i in range(1000)], ["a question"])
        self.assertEqual(len(seen), follow.SAMPLE)
        self.assertGreater(int(seen[-1]), 900)
        self.assertGreater(timed["index_s"], 0)


class FollowTest(unittest.TestCase):
    """`follow` and its command, on the real corpus and questions: only the models, the clock and the
    qdrant indexes are the test's."""
    TIMES = ({"index_s": 1.0, "query_ms": 10.0}, {"index_s": 6.0, "query_ms": 5.0}, {"index_s": 3.0, "query_ms": 10.0})

    def follow(self, *args):
        """The command run: its exit code, its result, what it said, and what each clock measured."""
        timed, times = [], iter(self.TIMES)

        def embedder(model, *, window, cache_dir):
            made = HashEmbedder(dimension=4, window=window)
            made.model, self.spec = model, MODELS[model]
            return made

        def clock(embedder, texts, questions):
            timed.append((embedder.model, list(texts), list(questions)))
            return next(times)

        def run(sections, questions, *, dense, sparse, **_):
            self.dense = dense
            return {s: {"sparse": s, "recall10": {q.id: float(s == follow.FRENCH) for q in questions if q.gold}}
                    for s in (None, *sparse)}

        out, err = io.StringIO(), io.StringIO()
        hub = types.SimpleNamespace(HfApi=lambda: Hub("onnx/model.onnx", "onnx/other.onnx"))
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(embedders, "FastEmbedDense", embedder), \
                mock.patch.object(follow, "_timed", clock), mock.patch.object(follow.sweep, "run", run), \
                mock.patch.object(follow, "machine", dict), mock.patch.dict(sys.modules, huggingface_hub=hub), \
                mock.patch.dict(MODELS), contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            path = Path(tmp) / "result.json"
            code = main(["follow", *args, "--json", str(path)])
            result = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
        return code, result, out.getvalue() + err.getvalue(), timed

    def test_a_model_is_timed_between_two_times_of_the_default(self):
        small = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
        code, result, _, timed = self.follow("--model", small)
        self.assertEqual((code, [model for model, _, _ in timed]), (0, [DEFAULT_MODEL, small, DEFAULT_MODEL]))
        self.assertEqual(result["ratio"], {"index_s": 3.0, "query_ms": 0.5})
        self.assertEqual(result["time"], self.TIMES[1])
        self.assertEqual((result["model"], result["window"], self.dense), (small, 128, ((small, 128),)))
        self.assertEqual(timed[0], timed[2], "both times of the default are of one work")
        self.assertEqual(result["chunks"], len(timed[1][1]), "each model is timed on its own chunks")
        self.assertGreater(len(timed[1][1]), len(timed[0][1]))
        self.assertEqual({k: s["gate"] for k, s in result["setups"].items()},
                         {"dense": False, "french": True, "english": False})
        self.assertEqual(result["setups"]["french"]["buckets"], dict.fromkeys((*BUCKETS, "all"), 1.0))
        self.assertNotIn("entry", result)

    def test_a_repository_is_run_as_asked_and_gives_its_entry(self):
        code, result, said, timed = self.follow(
            "--repository=a/b", "--revision=" + "c" * 40, "--file=onnx/other.onnx", "--pooling=CLS", "--window=256",
            "--query-prefix=q: ", "--document-prefix=d: ", "--holdout")
        self.assertEqual((self.spec.revision, self.spec.files), ("c" * 40, ("onnx/other.onnx",)), "the model loaded")
        self.assertEqual((code, timed[1][0], self.dense), (0, "a/b", (("a/b", 256),)))
        self.assertEqual({k: result["entry"][k] for k in ("repo", "revision", "pooling", "query_prefix", "passage_prefix",
                                                          "trained", "dimension", "files")},
                         {"repo": "a/b", "revision": "c" * 40, "pooling": "CLS", "query_prefix": "q: ",
                          "passage_prefix": "d: ", "trained": 256, "dimension": 4, "files": ["onnx/other.onnx"]})
        self.assertIn('"pooling": "CLS"', said)
        held = [q.question for q in follow.load_gold(ROOT / "memory" / "bench" / "holdout.jsonl")]
        self.assertEqual((result["questions"], timed[1][2]), ("holdout.jsonl", held))

    def test_one_model_and_one_only_is_followed(self):
        for args, said in (((), "and not both"), (("--model", DEFAULT_MODEL, "--repository=a/b"), "and not both"),
                           (("--repository", DEFAULT_MODEL), "name it as a model"), (("--model=a/b",), "by its repository")):
            with self.subTest(args=args):
                code, result, printed, timed = self.follow(*args)
                self.assertEqual((code, result, timed), (2, None, []))
                self.assertIn(said, printed)


class TableTest(unittest.TestCase):
    def test_what_did_not_move_is_said_so(self):
        results = [result("other", 0.8, index=4.0), result(DEFAULT_MODEL)]
        text = follow.table(results, follow.record(results))
        self.assertIn("Nothing moved", text)
        self.assertLess(text.index(DEFAULT_MODEL), text.index("| other"), "the default first")
        self.assertIn("-0.100 [-0.100, -0.100]", text)

    def test_a_recall_or_a_ratio_that_moved_is_pointed_at(self):
        held = follow.record([result(DEFAULT_MODEL), result("other", 0.8, index=4.0)])
        text = follow.table([result(DEFAULT_MODEL, 0.86), result("other", 0.8, index=7.0)], held)
        self.assertIn("recall@10 0.860, recorded at 0.900", text)
        self.assertIn("× 7.00 the default's time, recorded at × 4.00", text)
        self.assertNotIn("other, dense", text)
        self.assertIn("no number recorded", follow.table([result("new")], held))
        text = follow.table([result(DEFAULT_MODEL, questions="holdout.jsonl")], {})
        self.assertIn("held-out questions have no recorded number", text)
        self.assertNotIn("recorded yet", text)

    def test_a_row_reads_each_setup_and_bucket_in_its_column(self):
        def row(model, base, gates):
            made = result(model)
            made["setups"] = {k: {"recall10": {f"{b}{i}": base + n / 100 for b in BUCKETS for i in range(5)}, "gate": gates[n],
                                  "buckets": {b: base + n / 100 + m / 1000 for m, b in enumerate((*BUCKETS, "all"))}}
                              for n, (k, _) in enumerate(follow.SETUPS)}
            return made
        ours, other = row(DEFAULT_MODEL, 0.8, (False, True, False)), row("other", 0.5, (True, False, True))
        third = row("third", 0.6, (False, True, False))
        other["setups"]["dense"]["recall10"] = ours["setups"]["dense"]["recall10"]
        text = follow.table([other, ours, third], follow.record([ours, other, third]))
        rows = [line for line in text.splitlines() if line.startswith("| ")][1:]
        self.assertEqual([r.split(" | ")[0] for r in rows], [f"| {DEFAULT_MODEL}", "| third", "| other"])
        self.assertTrue(rows[0].startswith(f"| {DEFAULT_MODEL} | 0.804 | 0.814 | 0.824 | 0.812 | pass | — | "), rows[0])
        self.assertTrue(rows[2].startswith("| other | 0.504 | 0.514 | 0.524 | 0.512 | fail | -0.300 [-0.300, -0.300] | "), rows[2])
        code, _, _ = self.run_table(ours)
        self.assertEqual(code, 0, "the gate is asked of the default with BM25's French stemmer")

    def test_a_rise_and_a_faster_model_are_pointed_at_too(self):
        held = follow.record([result(DEFAULT_MODEL, 0.86, index=4.0), result("kept", 0.5)])
        text = follow.table([result(DEFAULT_MODEL, 0.9, index=2.0)], held)
        self.assertIn("recall@10 0.900, recorded at 0.860", text)
        self.assertIn("× 2.00 the default's time, recorded at × 4.00", text)
        code, said, recorded = self.run_table(result(DEFAULT_MODEL, 0.9, index=2.0), held=held)
        self.assertIn("recorded at 0.860", said, "the command reads the numbers it is given")
        self.assertEqual((code, set(recorded["models"])), (0, {DEFAULT_MODEL, "kept"}))

    def run_table(self, *results, held=None):
        with tempfile.TemporaryDirectory() as tmp:
            files = []
            for i, r in enumerate(results):
                files.append(Path(tmp) / f"{i}.json")
                files[-1].write_text(json.dumps(r), encoding="utf-8")
            out, recorded, reference = io.StringIO(), Path(tmp) / "reference.json", Path(tmp) / "held.json"
            reference.write_text(json.dumps(held or {}), encoding="utf-8")
            with contextlib.redirect_stdout(out):
                code = main(["table", *map(str, files), "--reference", str(reference), "--record", str(recorded)])
            return code, out.getvalue(), json.loads(recorded.read_text(encoding="utf-8"))

    def test_only_the_default_failing_the_gate_is_red(self):
        code, _, recorded = self.run_table(result(DEFAULT_MODEL), result("other", 0.2, gate=False))
        self.assertEqual((code, set(recorded["models"])), (0, {DEFAULT_MODEL, "other"}))
        code, out, _ = self.run_table(result(DEFAULT_MODEL, gate=False))
        self.assertEqual(code, 1)
        self.assertIn("no longer passes the gate", out)

    def test_a_run_records_its_models_and_keeps_the_others(self):
        held = follow.record([result(DEFAULT_MODEL), result("other", 0.8)])
        tried = dict(result("tried"), entry={"name": "tried"})
        now = follow.record([result(DEFAULT_MODEL, 0.7), tried], held)["models"]
        self.assertEqual(set(now), {DEFAULT_MODEL, "other"}, "a model the engine does not have is not recorded")
        self.assertEqual((now[DEFAULT_MODEL]["recall10"]["dense"], now["other"]["recall10"]["dense"]), (0.7, 0.8))

    def test_the_held_out_questions_are_not_recorded(self):
        with tempfile.TemporaryDirectory() as tmp:
            path, recorded = Path(tmp) / "r.json", Path(tmp) / "reference.json"
            path.write_text(json.dumps(result(DEFAULT_MODEL, questions="holdout.jsonl")), encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main(["table", str(path), "--record", str(recorded)]), 0)
            self.assertFalse(recorded.exists())

    def test_the_numbers_recorded_are_of_models_the_engine_has(self):
        path = ROOT / "memory" / "bench" / "reference.json"
        held = json.loads(path.read_text(encoding="utf-8"))
        self.assertLessEqual(set(held["models"]), set(MODELS))
        self.assertIn(DEFAULT_MODEL, held["models"])


class WorkflowTest(unittest.TestCase):
    def test_no_input_is_written_into_a_script(self):
        text = (ROOT / ".github" / "workflows" / "memory-bench.yml").read_text(encoding="utf-8")
        scripts = re.findall(r"^( *)(- )?run:(.*\n(?:\1(?(2)  ) +\S.*\n|\s*\n)*)", text, re.M)
        self.assertEqual(len(scripts), len(re.findall(r"\brun:", text)), "every script is read")
        for _, _, script in scripts:
            self.assertNotIn("${{", script)


if __name__ == "__main__":
    unittest.main()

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

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "memory"))
sys.path.insert(0, str(ROOT / "core"))

from cortex_memory.bench import follow                                 # noqa: E402
from cortex_memory.bench.__main__ import main                          # noqa: E402
from cortex_memory.embedders import MODELS                             # noqa: E402
from cortex_memory.settings import DEFAULT_MODEL                      # noqa: E402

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

    def test_a_sample_spreads_over_the_corpus(self):
        seen = []
        embedder = types.SimpleNamespace(embed_documents=seen.extend, embed_query=lambda q: None)
        timed = follow._timed(embedder, [str(i) for i in range(1000)], ["a question"])
        self.assertEqual(len(seen), follow.SAMPLE)
        self.assertGreater(int(seen[-1]), 900)
        self.assertGreater(timed["index_s"], 0)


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

    def run_table(self, *results):
        with tempfile.TemporaryDirectory() as tmp:
            files = []
            for i, r in enumerate(results):
                files.append(Path(tmp) / f"{i}.json")
                files[-1].write_text(json.dumps(r), encoding="utf-8")
            out, recorded = io.StringIO(), Path(tmp) / "reference.json"
            with contextlib.redirect_stdout(out):
                code = main(["table", *map(str, files), "--record", str(recorded)])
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
        for script in re.findall(r"run: \|\n((?: {10,}.*\n)+)", text):
            self.assertNotIn("${{", script)


if __name__ == "__main__":
    unittest.main()

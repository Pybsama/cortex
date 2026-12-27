"""Phase 3's measurement: the decisions it takes, and a setup over qdrant with the test embedder."""

import io
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "memory"))
sys.path.insert(0, str(ROOT / "core"))

from cortex_memory.bench import __main__ as command, sweep             # noqa: E402
from cortex_memory.bench.gold import Question                          # noqa: E402
from cortex_memory.sections import split_sections                      # noqa: E402

KEY = ("docs/a.md", ("A",), 0)
OTHER = ("docs/b.md", ("B",), 0)


def question(qid, bucket, gold=(KEY,)):
    return Question(qid, bucket, f"{qid} question", f"{qid} paraphrase", tuple(gold), "")


class DecisionsTest(unittest.TestCase):
    def groups(self, n=30):
        ids = {b: [f"{b}{i}" for i in range(n)] for b in ("fr-fr", "en-en", "fr-en", "identifiers")}
        ids["all"] = [i for v in ids.values() for i in v]
        return ids

    def test_the_gate_wants_fr_en_and_no_loss_elsewhere(self):
        groups = self.groups()
        bm25 = {i: (0.0 if i.startswith("fr-en") else 0.9) for i in groups["all"]}
        good = {i: (0.8 if i.startswith("fr-en") else 0.85) for i in groups["all"]}
        self.assertTrue(sweep.gate(good, bm25, groups)["passes"])
        poor = {i: (0.8 if i.startswith("fr-en") else 0.5) for i in groups["all"]}
        self.assertFalse(sweep.gate(poor, bm25, groups)["passes"], "a clear loss on the same-language buckets fails")
        none = {i: 0.9 for i in groups["all"]}
        none.update({i: 0.0 for i in groups["fr-en"]})
        self.assertFalse(sweep.gate(none, bm25, groups)["passes"], "no gain on French questions on English text")

    def test_hybrid_must_win_the_identifiers(self):
        groups = self.groups()
        dense = {i: (0.4 if i.startswith("identifiers") else 0.7) for i in groups["all"]}
        hybrid = {i: (0.9 if i.startswith("identifiers") else 0.7) for i in groups["all"]}
        self.assertTrue(sweep.hybrid_verdict(hybrid, dense, groups)["passes"])
        self.assertFalse(sweep.hybrid_verdict(dense, dense, groups)["passes"])

    def test_the_cut_keeps_by_dense_or_by_sparse_rank_and_score(self):
        chunks = [[list(KEY[:1]) + [list(KEY[1]), 0], 0.9, None, None],
                  [list(OTHER[:1]) + [list(OTHER[1]), 0], 0.2, 1, 5.0]]
        self.assertEqual(sweep._kept(chunks, 0.5, 0, 0.0), [KEY])
        self.assertEqual(sweep._kept(chunks, 0.5, 3, 1.0), [KEY, OTHER])
        self.assertEqual(sweep._kept(chunks, 0.5, 3, 6.0), [KEY], "a sparse score below s is cut")
        self.assertEqual(sweep._kept(chunks, 0.95, 3, 0.0, relative=0.5), [OTHER],
                         "the relative cut keeps the first sparse hit: its ratio is 1")

    def test_the_curve_counts_empty_answers(self):
        raw = {"chunks": {"q1 question": [[["docs/a.md", ["A"], 0], 0.8, None, None]],
                          "q1 paraphrase": [[["docs/b.md", ["B"], 0], 0.4, None, None]],
                          "n1 question": [[["docs/b.md", ["B"], 0], 0.35, None, None]],
                          "n1 paraphrase": []}}
        qs = [question("q1", "en-en"), question("n1", "none", ())]
        row = next(r for r in sweep.cut_curve(raw, qs, rs=(0,)) if r["t"] == 0.5)
        self.assertEqual((row["recall"], row["empty_on_none"]), (0.5, 1.0))
        self.assertEqual(row["precision"], 1.0)


def results(questions):
    """What `models --json` writes, for three dense setups — e5 and potion alike, MiniLM behind — and a
    hybrid over potion that wins the identifiers."""
    best = {q.id: i % 10 > 0 for i, q in enumerate(questions) if q.gold}
    dense = {q.id: float(best[q.id] and (q.bucket != "identifiers" or i % 10 < 4)) for i, q in enumerate(questions) if q.gold}
    behind = {i: v if n % 2 else 0.0 for n, (i, v) in enumerate(dense.items())}
    out = {}
    for model, sparse, points, recall in ((sweep.E5, None, 30, dense), (sweep.POTION, None, 20, dense),
                                          (sweep.MINILM, None, 10, behind),
                                          (sweep.POTION, "Qdrant/bm25@french", 20, {i: float(v) for i, v in best.items()})):
        chunks = {w: [[["docs/a.md", ["A"], 0], 0.9 if q.gold else 0.1, 1 if sparse else None, 4.0 if sparse else None],
                      [["docs/b.md", ["B"], 0], 0.4, 2 if sparse else None, 3.0 if sparse else None]]
                  for q in questions for w in q.wordings}
        zero = {i: 0.0 for i in recall}
        out[sweep.Setup(model, 512, sparse).name] = {
            "model": model, "window": 512, "sparse": sparse, "points": points, "chunks_per_section": 1.0, "index_s": 0.0,
            "median_query_ms": 0.0, "recall5": recall, "recall10": recall, "mrr": recall, "wording_gap": zero,
            "empty_on_none": {q.id: 0.0 for q in questions if not q.gold}, "chunks": chunks}
    return out


class DecideTest(unittest.TestCase):
    """The commands of bench.md's decisions: what they print is what the functions decide."""

    def setUp(self):
        self.questions = [question(f"{b}{i}", b) for b in ("fr-fr", "en-en", "fr-en", "identifiers") for i in range(30)]
        self.questions += [question(f"none{i}", "none", ()) for i in range(4)]
        self.sections = split_sections("docs/a.md", "# A\n\nThe gate.\n", "docs") + \
            split_sections("docs/b.md", "# B\n\nThe team.\n", "docs")
        load = mock.patch.object(command, "_load", return_value=(self.sections, self.questions))
        size = mock.patch.object(sweep, "size_for", return_value=(35, 0.88))          # its simulation takes a minute
        load.start()
        self.addCleanup(load.stop)
        self.size_for = size.start()
        self.addCleanup(size.stop)

    def main(self, *args):
        with redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()) as errors:
            return command.main([str(a) for a in args]), out.getvalue(), errors.getvalue()

    def decide(self, *args, only=""):
        found = {name: raw for name, raw in results(self.questions).items() if name.endswith(only)}
        with tempfile.TemporaryDirectory() as tmp:
            sweep.write_json(Path(tmp) / "r.json", found)
            code, out, _ = self.main("decide", Path(tmp) / "r.json", *args)
        self.assertEqual(code, 0)
        return out

    def test_of_two_setups_alike_the_one_of_fewer_points_is_the_default(self):
        found = sweep.choose(results(self.questions), self.questions)
        potion, e5, behind = "potion-multilingual-128M@512", "multilingual-e5-large@512", sweep.Setup(sweep.MINILM, 512).name
        self.assertEqual((found["chosen"], found["tied"]), (potion, sorted([potion, e5])))
        out = self.decide()
        self.assertIn(f"The default dense setup: {potion}.", out)
        self.assertRegex(out, rf"(?m)^{behind} - {e5}, recall@10, all: -0\.\d+ \[-")

    def test_the_verdicts_and_the_sizes_come_with_their_numbers(self):
        out, hybrid = self.decide(), "potion-multilingual-128M@512+bm25@french"
        self.assertRegex(out, rf"(?m)^\| {re.escape(hybrid)} \| \+0\.600 \[.*\| pass \|$")
        self.size_for.assert_called_once_with(0.3, 0.20, margin=0.0, target=0.8, coupling=0.4, ceiling=200)
        self.assertIn(f"| {hybrid} over {hybrid.split('+')[0]}, identifiers | 0.300 | 0.40 | 35 | 0.88 | 30 |", out)

    def test_the_cut_is_the_best_setup_s_at_the_cosines_asked(self):
        out = self.decide("--t", "0.5")
        self.assertIn("The cut, on potion-multilingual-128M@512+bm25@french.", out)
        self.assertIn("p10 / p25 / p50 / p75 / p90: 3.00 / 3.00 / 3.00 / 4.00 / 4.00", out)
        self.assertEqual([line for line in out.splitlines() if line.startswith("| 0.")], [
            "| 0.5 | 0 | — | 1.000 | 1.000 | 1.000 |",
            "| 0.5 | 3 | ≥ 3.00 | 0.500 | 1.000 | 0.000 |",
            "| 0.5 | 3 | ≥ 4.00 | 1.000 | 1.000 | 0.000 |",
            "| 0.5 | 3 | ≥ 3.00 and ≥ 0.5 × the best | 0.500 | 1.000 | 0.000 |",
            "| 0.5 | 3 | ≥ 3.00 and ≥ 0.8 × the best | 1.000 | 1.000 | 0.000 |"])
        dense = self.decide("--setup", "multilingual-e5-large@512")
        self.assertIn("p90: none", dense)
        self.assertEqual({call.args[1:] for call in command._load.call_args_list}, {("gold.jsonl",)})
        command._load.reset_mock()
        self.decide("--holdout")
        with tempfile.TemporaryDirectory() as tmp:
            sweep.write_json(Path(tmp) / "r.json", results(self.questions[1:]))
            code, _, errors = self.main("decide", Path(tmp) / "r.json", "--holdout")
        self.assertEqual((code, errors), (2, f"{Path(tmp) / 'r.json'} was not measured on every question of holdout.jsonl\n"))
        self.assertEqual({call.args[1:] for call in command._load.call_args_list}, {("holdout.jsonl",)})
        self.assertEqual(len([line for line in dense.splitlines() if line.startswith("| 0.")]), len(sweep.T_GRID))

    def test_a_file_with_no_dense_setup_gives_the_cut(self):
        out = self.decide("--t", "0.5", only="+bm25@french")
        self.assertIn("No dense setup in this file", out)
        self.assertNotIn("The default dense setup", out)
        self.assertIn("The cut, on potion-multilingual-128M@512+bm25@french.", out)

    def test_the_drift_cuts_both_collections_at_the_first_one_s_scores(self):
        name = "potion-multilingual-128M@512+bm25@french"
        alone, beside = results(self.questions)[name], results(self.questions)[name]
        for chunks in beside["chunks"].values():
            for chunk in chunks:
                chunk[3] *= 2
        beside["recall10"] = dict.fromkeys(alone["recall10"], 0.0)
        lost = sum(alone["recall10"].values()) / len(alone["recall10"])
        with mock.patch.object(sweep, "drift", return_value={"alone": alone, "with a second corpus": beside}) as drift:
            code, out, _ = self.main("drift", name, "--models", "/m", "--t", "0.5")
        self.assertEqual((code, drift.call_args.args[0].name, drift.call_args.kwargs), (0, name, {"cache": "/m"}))
        self.assertIn("p90: 6.00 / 6.00 / 6.00 / 8.00 / 8.00", out)
        self.assertEqual(out.count("| 0.5 | 3 | ≥ 4.00 |"), 2)
        self.assertIn(f"with a second corpus - alone, recall@10, all: -{lost:.3f} [-", out)
        code, _, errors = self.main("drift", "nope")
        self.assertEqual(code, 2)
        self.assertIn(name, errors)


try:
    import qdrant_client  # noqa: F401
except ImportError:
    qdrant_client = None


@unittest.skipIf(qdrant_client is None, "qdrant-client is not installed")
class EngineTest(unittest.TestCase):
    def test_the_command_runs_from_memory_as_documented(self):
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        done = subprocess.run([sys.executable, "-m", "cortex_memory.bench", "models", "--only", "no such setup"],
                              cwd=ROOT / "memory", env=env, capture_output=True, text=True, encoding="utf-8")
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn("| Setup |", done.stdout)

    def test_a_setup_folds_chunks_to_sections(self):
        from cortex_memory.bench.models import Engine, Setup, chunk_corpus
        from cortex_memory.testing import HashEmbedder, HashSparseEncoder
        embedder, sparse = HashEmbedder(dimension=32, window=16), HashSparseEncoder()
        text = "# Gate\n\n" + " ".join(f"the release gate checks version {i}." for i in range(20)) + \
               "\n\n# Team\n\nA team's folder holds roles and capabilities.\n"
        sections = split_sections("docs/x.md", text, "docs")
        chunked = chunk_corpus(embedder, sections)
        self.assertGreater(len(chunked.texts), len(sections), "a long section takes several chunks")
        chunked.dense = embedder.embed_documents(chunked.texts)
        engine = Engine(Setup("test", 16, "hash"), embedder, sparse, chunked,
                        sparse.encode_documents(chunked.texts))
        hits = engine("release gate version", 10)
        self.assertEqual(len(hits), len({tuple(h) for h in hits}), "each section once")
        self.assertEqual(next(iter(hits[0]))[1], ("Gate",))
        self.assertTrue(any(c[2] is not None for c in engine.ask("release gate version").chunks))
        engine.close()

    def test_a_second_corpus_moves_the_sparse_scores_and_answers_nothing(self):
        from cortex_memory import embedders
        from cortex_memory.testing import HashEmbedder, HashSparseEncoder
        sections = split_sections("docs/a.md", "# A\n\nThe release gate checks a version.\n", "docs")
        extra = split_sections("extra/x.md", "".join(f"# X{i}\n\nAnother package {i}.\n\n" for i in range(30)), "docs")
        with mock.patch.object(embedders, "FastEmbedDense", lambda *a, **k: HashEmbedder(dimension=32, window=64)), \
                mock.patch.object(sweep, "_sparse_encoder", lambda *a: HashSparseEncoder()), \
                mock.patch.object(sweep, "extra_corpus", return_value=extra):
            alone, beside = sweep.drift(sweep.setups()[1], sections, [Question("q", "en-en", "release gate", "gate version",
                                        (sections[0].key,), "")], cache=None).values()
        self.assertEqual((alone["points"], beside["points"], beside["extra_points"]), (1, 31, 30))
        self.assertEqual((alone["recall10"], beside["recall10"]), ({"q": 1.0}, {"q": 1.0}))
        score = lambda raw: raw["chunks"]["release gate"][0][3]                                      # noqa: E731
        self.assertGreater(score(beside), score(alone))


if __name__ == "__main__":
    unittest.main()

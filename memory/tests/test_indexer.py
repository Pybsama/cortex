"""Indexing over the reference store: deterministic ids, nothing embedded twice (ADR-016 §3.4, phase 2)."""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "memory"))
sys.path.insert(0, str(ROOT / "core"))

from cortex_core.vectors import InMemoryVectorStore                       # noqa: E402
from cortex_memory.indexer import Indexer, collection_name                 # noqa: E402
from cortex_memory.sources import Source, SourceError, Tree, source_for, working_tree  # noqa: E402
from cortex_memory.testing import HashEmbedder, HashSparseEncoder         # noqa: E402

SOURCE = Source("github.com/org/x", "git", "/x", "local:/x")


def tree(files):
    return Tree(files, lambda p, limit=None: files[p].encode("utf-8"))


class IndexerTest(unittest.TestCase):
    def setUp(self):
        self.store = InMemoryVectorStore()
        self.embedder = HashEmbedder(window=64)
        self.indexer = Indexer(self.store, self.embedder, HashSparseEncoder())
        self.files = {"agents/roles/r.md": "# Role\n\nDoes things.\n\n## Duty\n\nMore.",
                      "docs/a.md": "# A\n\nAlpha text.\n\n# A\n\nSecond A."}

    def ids(self):
        return sorted(pid for pid, _ in self.store.points(self.indexer.collection))

    def test_the_collection_is_named_by_the_model(self):
        self.assertEqual(collection_name("fastembed:intfloat/multilingual-e5-large"),
                         "cortex_documents__fastembed_intfloat_multilingual_e5_large")

    def test_a_byte_order_mark_hides_no_heading(self):
        self.indexer.index(SOURCE, tree({"docs/a.md": "\ufeff# A\n\nAlpha text."}))
        (_, payload), = self.store.points(self.indexer.collection)
        self.assertEqual((payload["heading"], payload["text"]), (["A"], "Alpha text."))

    def test_payload(self):
        self.indexer.index(SOURCE, tree(self.files))
        payloads = [p for _, p in self.store.points(self.indexer.collection)]
        second = [p for p in payloads if p["path"] == "docs/a.md" and p["occurrence"] == 1]
        self.assertEqual(len(second), 1)
        p = second[0]
        self.assertEqual((p["kind"], p["source"], p["ref"], p["class"], p["heading"], p["chunk"], p["spec_version"]),
                         ("document", "github.com/org/x", "local:/x", "docs", ["A"], 0, ""))
        self.assertEqual(p["text"], "Second A.")
        self.assertEqual(len(p["hash"]), 64)

    def test_an_unchanged_section_is_not_embedded_again(self):
        first = self.indexer.index(SOURCE, tree(self.files))
        before, embedded = self.ids(), self.embedder.embedded
        again = self.indexer.index(SOURCE, tree(self.files))
        self.assertEqual((again.added, again.updated, again.deleted, again.chunks), (0, 0, 0, 0))
        self.assertEqual(again.unchanged, first.added)
        self.assertEqual(self.embedder.embedded, embedded)
        self.assertEqual(self.ids(), before)

    def test_a_change_embeds_its_section_alone_and_a_removal_deletes(self):
        self.indexer.index(SOURCE, tree(self.files))
        changed = dict(self.files, **{"docs/a.md": "# A\n\nAlpha text, changed.\n\n# A\n\nSecond A."})
        del changed["agents/roles/r.md"]
        report = self.indexer.index(SOURCE, tree(changed))
        self.assertEqual((report.added, report.updated, report.unchanged, report.deleted), (0, 1, 1, 2))
        self.assertEqual({p["path"] for _, p in self.store.points(self.indexer.collection)}, {"docs/a.md"})

    def test_a_file_no_longer_selected_is_deleted(self):
        self.indexer.index(SOURCE, tree(self.files))
        report = self.indexer.index(SOURCE, tree(self.files), docs=["elsewhere"])
        self.assertEqual(report.deleted, 2)

    def test_a_section_that_shrinks_leaves_no_chunk_behind(self):
        long = {"docs/a.md": "# A\n\n" + " ".join(f"word{i}" for i in range(300))}
        first = self.indexer.index(SOURCE, tree(long))
        self.assertGreater(first.chunks, 2)
        report = self.indexer.index(SOURCE, tree({"docs/a.md": "# A\n\nShort."}))
        self.assertEqual((report.updated, report.chunks), (1, 1))
        self.assertEqual([p["text"] for _, p in self.store.points(self.indexer.collection)], ["Short."])

    def test_two_checkouts_of_one_source_never_touch_each_other(self):
        other = Source(SOURCE.id, "git", "/elsewhere", "local:/elsewhere")
        self.indexer.index(SOURCE, tree(self.files))
        before = self.ids()
        report = self.indexer.index(other, tree(self.files))
        self.assertEqual((report.unchanged, len(self.ids())), (0, 2 * len(before)))
        self.indexer.index(other, tree({}))
        self.assertEqual(self.ids(), before, "emptying one checkout leaves the other's points")
        hits = self.indexer.search("Alpha text", [other], limit=10)
        self.assertEqual(hits, [])

    def test_a_spec_s_version_is_in_its_payload(self):
        self.indexer.index(Source("cortex-spec@1.11.0", "spec", "/store/1.11.0", "", "1.11.0"), tree(self.files))
        payloads = [p for _, p in self.store.points(self.indexer.collection)]
        self.assertEqual({(p["ref"], p["spec_version"]) for p in payloads}, {("", "1.11.0")})

    def test_a_section_whose_class_changes_is_written_again(self):
        self.files["cortex-memory.toml"] = 'docs = ["."]'
        self.files["roles/x.md"] = "# X\n\nOne text."
        self.indexer.index(SOURCE, tree(self.files))
        self.files["cortex-memory.toml"] = 'docs = ["."]\ncascade = ["."]'
        report = self.indexer.index(SOURCE, tree(self.files))
        self.assertEqual((report.added, report.updated, report.deleted), (0, 1, 0))
        classes = [p["class"] for _, p in self.store.points(self.indexer.collection) if p["path"] == "roles/x.md"]
        self.assertEqual(classes, ["cascade"])

    def test_a_rebuild_gives_the_same_ids(self):
        self.indexer.index(SOURCE, tree(self.files))
        before = self.ids()
        report = self.indexer.index(SOURCE, tree(self.files), rebuild=True)
        self.assertEqual(report.unchanged, 0)
        self.assertEqual(self.ids(), before)

    def test_a_rebuild_that_cannot_read_a_file_keeps_what_the_store_holds(self):
        self.indexer.index(SOURCE, tree(self.files))
        held = self.ids()

        def fails(path, limit=None):
            raise SourceError(path)
        with self.assertRaises(SourceError):
            self.indexer.index(SOURCE, Tree(self.files, fails), rebuild=True)
        self.assertEqual(self.ids(), held)

    def test_search_stays_in_its_sources_and_classes(self):
        other = Source("github.com/org/y", "git", "/y", "local:/y")
        self.indexer.index(SOURCE, tree(self.files))
        self.indexer.index(other, tree({"docs/b.md": "# B\n\nAlpha text too."}))
        hits = self.indexer.search("Alpha text", [SOURCE], limit=10)
        self.assertTrue(hits and all(h.payload["source"] == SOURCE.id for h in hits))
        hits = self.indexer.search("Alpha text", [SOURCE, other], limit=10, classes=["cascade"])
        self.assertTrue(hits and all(h.payload["class"] == "cascade" for h in hits))


class ThisRepositoryTest(unittest.TestCase):
    """Phase 2's acceptance: an index of this repository rebuilt twice gives the same ids, and an
    unchanged file is not embedded again."""

    def test_rebuilt_twice_the_same_ids(self):
        source = source_for(ROOT)
        files = working_tree(source)
        runs = []
        for _ in range(2):
            store, embedder = InMemoryVectorStore(), HashEmbedder(dimension=16, window=128)
            indexer = Indexer(store, embedder)
            report = indexer.index(source, files)
            runs.append(sorted(pid for pid, _ in store.points(indexer.collection)))
        self.assertGreater(len(runs[0]), 1000)
        self.assertEqual(runs[0], runs[1])
        again = indexer.index(source, files)
        self.assertEqual((again.chunks, again.added, again.updated, again.deleted), (0, 0, 0, 0))
        self.assertEqual(again.unchanged, report.added)


if __name__ == "__main__":
    unittest.main()

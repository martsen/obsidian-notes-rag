"""Watcher tests."""
import shutil
import tempfile
import unittest
from pathlib import Path

from obsidian_rag.indexer import IndexerConfig
from obsidian_rag.store import VectorStore
from obsidian_rag.watcher import NoteEventHandler


class FakeEmbedder:
    """Embedder without a network: no embedding service in tests."""

    def __init__(self):
        self.texts = []

    def embed(self, text, task_type="search_document"):
        self.texts.append(text)
        return [0.1, 0.2, 0.3, 0.4]

    def close(self):
        pass


class ExcludePatterns(unittest.TestCase):
    def test_file_excluded_in_config_is_ignored_by_the_watcher(self):
        tmp = Path(tempfile.mkdtemp(prefix="onr-test-")).resolve()
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        vault = tmp / "vault"
        vault.mkdir()
        store = VectorStore(data_path=str(tmp / "data"))
        self.addCleanup(store.db.close)
        handler = NoteEventHandler(
            vault_path=vault, embedder=FakeEmbedder(), store=store, debounce_delay=0.05,
            indexer_config=IndexerConfig(extra_exclude_patterns=["drafts/*"]),
        )
        self.addCleanup(handler.shutdown)
        self.assertTrue(handler._should_ignore(vault / "drafts" / "x.md"))
        self.assertFalse(handler._should_ignore(vault / "notes" / "x.md"))

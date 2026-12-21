"""Tests for CLI commands."""

from click.testing import CliRunner
from unittest.mock import patch, MagicMock

from obsidian_rag.cli import main


class TestIndexCommand:
    def test_index_with_path_filter(self, tmp_path):
        """Verify --path-filter option is accepted and passed through."""
        runner = CliRunner()
        with patch("obsidian_rag.cli.create_embedder") as mock_embedder, \
             patch("obsidian_rag.cli.VectorStore") as mock_store, \
             patch("obsidian_rag.cli.VaultIndexer") as mock_indexer:
            mock_embedder.return_value = MagicMock()
            mock_embedder.return_value.close = MagicMock()
            mock_store.return_value = MagicMock()
            mock_store.return_value.get_stats.return_value = {"count": 0}
            mock_indexer.return_value.iter_markdown_files.return_value = []

            result = runner.invoke(
                main, ["--vault", str(tmp_path), "index", "--path-filter", "Daily Notes/"]
            )
            assert result.exit_code == 0


class TestSimilarCommand:
    def test_similar_shows_results(self):
        """Verify similar command accepts note-path and displays results."""
        runner = CliRunner()
        with patch("obsidian_rag.cli.create_embedder") as mock_embedder, \
             patch("obsidian_rag.cli.VectorStore") as mock_store:
            embedder_instance = MagicMock()
            embedder_instance.embed.return_value = [0.1] * 1536
            embedder_instance.close = MagicMock()
            mock_embedder.return_value = embedder_instance

            store_instance = MagicMock()
            store_instance.get_by_file.return_value = [
                {"content": "Note content", "metadata": {"file_path": "test.md", "heading": ""}}
            ]
            store_instance.search.return_value = [
                {"content": "Similar note", "metadata": {"file_path": "other.md", "heading": "Section"}, "distance": 0.2}
            ]
            mock_store.return_value = store_instance

            result = runner.invoke(main, ["similar", "test.md"])
            assert result.exit_code == 0
            assert "other.md" in result.output


class TestContextCommand:
    def test_context_shows_note_and_similar(self):
        """Verify context command shows note content and similar notes."""
        runner = CliRunner()
        with patch("obsidian_rag.cli.create_embedder") as mock_embedder, \
             patch("obsidian_rag.cli.VectorStore") as mock_store:
            embedder_instance = MagicMock()
            embedder_instance.embed.return_value = [0.1] * 1536
            embedder_instance.close = MagicMock()
            mock_embedder.return_value = embedder_instance

            store_instance = MagicMock()
            store_instance.get_by_file.return_value = [
                {"content": "Note content here", "metadata": {"file_path": "test.md", "heading": ""}}
            ]
            store_instance.search.return_value = [
                {"content": "Related note", "metadata": {"file_path": "related.md", "heading": "Intro"}, "distance": 0.3}
            ]
            mock_store.return_value = store_instance

            result = runner.invoke(main, ["context", "test.md"])
            assert result.exit_code == 0
            assert "Note content here" in result.output
            assert "related.md" in result.output


class TestRootAlias:
    def test_root_is_accepted_as_vault_alias(self, tmp_path):
        runner = CliRunner()
        result = runner.invoke(
            main, ["--root", str(tmp_path), "--data", str(tmp_path), "stats"]
        )
        assert result.exit_code == 0, result.output


class TestEmbeddingModelGuard:
    def test_search_with_another_model_than_the_index_was_built_with_is_refused(self, tmp_path):
        from obsidian_rag.store import VectorStore

        VectorStore(data_path=str(tmp_path)).bind_embedding_model("ollama:bge-m3:latest")
        runner = CliRunner()
        with patch("obsidian_rag.cli.create_embedder") as mock_embedder:
            embedder = MagicMock()
            embedder.model_id = "lmstudio:giga-embeddings-instruct-480m"
            mock_embedder.return_value = embedder

            result = runner.invoke(main, ["--data", str(tmp_path), "search", "anything"])

        assert result.exit_code != 0
        assert "ollama:bge-m3:latest" in result.output
        assert "lmstudio:giga-embeddings-instruct-480m" in result.output
        embedder.embed.assert_not_called()

    def test_search_with_the_model_of_the_index_runs(self, tmp_path):
        from obsidian_rag.store import VectorStore

        VectorStore(data_path=str(tmp_path)).bind_embedding_model("ollama:bge-m3:latest")
        runner = CliRunner()
        with patch("obsidian_rag.cli.create_embedder") as mock_embedder:
            embedder = MagicMock()
            embedder.model_id = "ollama:bge-m3:latest"
            embedder.embed.return_value = [0.1, 0.2, 0.3, 0.4]
            mock_embedder.return_value = embedder

            result = runner.invoke(main, ["--data", str(tmp_path), "search", "anything"])

        assert result.exit_code == 0, result.output
        embedder.embed.assert_called_once()

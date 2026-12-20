"""Watcher tests: one cached link resolver and one worker thread."""
import shutil
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

from obsidian_rag.indexer import IndexerConfig
from obsidian_rag.store import VectorStore
from obsidian_rag.watcher import DebouncedHandler, NoteEventHandler


class FakeEmbedder:
    """Embedder without a network: no embedding service in tests."""

    def __init__(self):
        self.texts = []

    def embed(self, text, task_type="search_document"):
        self.texts.append(text)
        return [0.1, 0.2, 0.3, 0.4]

    def close(self):
        pass


def event(path, dest=None, is_directory=False):
    return SimpleNamespace(src_path=str(path), dest_path=str(dest) if dest else None,
                           is_directory=is_directory)


class HandlerCase(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="onr-test-")).resolve()
        self.vault = self.tmp / "vault"
        self.vault.mkdir()
        self.store = VectorStore(data_path=str(self.tmp / "data"))
        self.handler = NoteEventHandler(
            vault_path=self.vault, embedder=FakeEmbedder(), store=self.store,
            debounce_delay=0.05, indexer_config=IndexerConfig(),
        )
        self.walks = 0
        real_iter = self.handler.indexer.iter_markdown_files

        def counting_iter():
            self.walks += 1
            return real_iter()

        self.handler.indexer.iter_markdown_files = counting_iter

    def tearDown(self):
        self.handler.shutdown()
        self.store.db.close()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def write(self, rel, text):
        p = self.vault / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
        return p

    def links(self, rel):
        return sorted(self.store.get_links(rel))


class ResolverReuse(HandlerCase):
    def test_indexing_many_files_walks_the_vault_once(self):
        files = [self.write(f"n{i}.md", f"# N{i}\n\ntext [[n0]]\n") for i in range(6)]
        for f in files:
            self.handler._index_file(f)
        self.assertEqual(self.walks, 1, "the vault must be walked once for all files")
        self.assertEqual(self.links("n3.md"), ["n0.md"])

    def test_link_to_file_created_later_resolves_after_its_create_event(self):
        a = self.write("a.md", "# A\n\nsee [[b]]\n")
        self.handler._index_file(a)
        self.assertEqual(self.links("a.md"), [])
        b = self.write("b.md", "# B\n\ntext\n")
        self.handler.on_created(event(b))
        self.handler._index_file(a)
        self.assertEqual(self.links("a.md"), ["b.md"])
        self.assertEqual(self.walks, 1, "a new file joins the resolver without a walk")

    def test_link_to_deleted_file_stops_resolving(self):
        a = self.write("a.md", "# A\n\nsee [[b]]\n")
        b = self.write("b.md", "# B\n\ntext\n")
        self.handler._index_file(a)
        self.assertEqual(self.links("a.md"), ["b.md"])
        b.unlink()
        self.handler.on_deleted(event(b))
        self.handler._index_file(a)
        self.assertEqual(self.links("a.md"), [])

    def test_moved_file_resolves_under_new_name_only(self):
        a = self.write("a.md", "# A\n\n[[old]] and [[new]]\n")
        old = self.write("old.md", "# Old\n\ntext\n")
        self.handler._index_file(a)
        self.assertEqual(self.links("a.md"), ["old.md"])
        new = self.vault / "sub" / "new.md"
        new.parent.mkdir()
        old.rename(new)
        self.handler.on_moved(event(old, dest=new))
        self.handler._index_file(a)
        self.assertEqual(self.links("a.md"), ["sub/new.md"])

    def test_excluded_file_is_not_a_link_target(self):
        a = self.write("a.md", "# A\n\n[[secret]]\n")
        self.handler._index_file(a)
        s = self.write("attachments/secret.md", "# S\n\ntext\n")
        self.handler.exclude_patterns.append("attachments/*.md")
        self.handler.on_created(event(s))
        self.handler._index_file(a)
        self.assertEqual(self.links("a.md"), [])

    def test_cached_resolver_matches_a_fresh_one_after_events(self):
        a = self.write("a.md", "# A\n\n[[x]]\n")
        self.handler._index_file(a)
        x = self.write("d1/x.md", "# X\n\nt\n"); self.handler.on_created(event(x))
        y = self.write("d2/x.md", "# X2\n\nt\n"); self.handler.on_created(event(y))
        z = self.write("z.md", "# Z\n\nt\n"); self.handler.on_created(event(z))
        z2 = self.vault / "d1" / "zz.md"; z.rename(z2); self.handler.on_moved(event(z, dest=z2))
        y.unlink(); self.handler.on_deleted(event(y))
        self.handler._index_file(a)
        cached = self.handler._get_resolver()
        fresh = self.handler.indexer.build_resolver()
        self.assertEqual(cached.paths, fresh.paths)
        norm = lambda d: {k: sorted(v) for k, v in d.items()}
        self.assertEqual(norm(cached._by_name), norm(fresh._by_name))
        self.assertEqual(norm(cached._by_name_ci), norm(fresh._by_name_ci))

    def test_file_created_while_resolver_is_being_built_is_not_lost(self):
        a = self.write("a.md", "# A\n\n[[late]]\n")
        real_build = self.handler.indexer.build_resolver

        def slow_build():
            resolver = real_build()          # the walk is done, the file is not there yet
            late = self.write("late.md", "# L\n\nt\n")
            self.handler.on_created(event(late))   # the event arrives during the build
            return resolver

        self.handler.indexer.build_resolver = slow_build
        self.handler._index_file(a)
        self.assertEqual(self.links("a.md"), ["late.md"])

    def test_concurrent_first_use_builds_the_resolver_once(self):
        self.write("a.md", "# A\n\nt\n")
        real_build = self.handler.indexer.build_resolver
        builds = []

        def slow_build():
            builds.append(1)
            time.sleep(0.2)
            return real_build()

        self.handler.indexer.build_resolver = slow_build
        got = []
        threads = [threading.Thread(target=lambda: got.append(self.handler._get_resolver()))
                   for _ in range(4)]
        for t in threads: t.start()
        for t in threads: t.join()
        self.assertEqual(len(builds), 1)
        self.assertEqual(len({id(r) for r in got}), 1)

    def test_failed_embedding_keeps_the_previous_chunks(self):
        a = self.write("a.md", "# A\n\nfirst version\n")
        self.handler._index_file(a)
        count = lambda: self.store.db.execute(
            "select count(*) from chunks where file_path='a.md'").fetchone()[0]
        self.assertEqual(count(), 1)
        a.write_text("# A\n\nsecond version\n", encoding="utf-8")

        def broken(text, task_type="search_document"):
            raise RuntimeError("timed out")

        self.handler.embedder.embed = broken
        self.handler._index_file(a)
        self.assertEqual(count(), 1, "a failed embedding must leave the note in the index")

    def test_file_first_seen_by_a_modify_event_becomes_a_link_target(self):
        a = self.write("a.md", "# A\n\n[[b]]\n")
        self.handler._index_file(a)
        b = self.write("b.md", "# B\n\nt\n")   # no create event arrived
        self.handler._index_file(b)              # the file reaches indexing as modified
        self.handler._index_file(a)
        self.assertEqual(self.links("a.md"), ["b.md"])
        self.assertEqual(self.walks, 1)

    def test_event_handlers_do_no_pattern_matching(self):
        """Event handlers must be cheap: slow intake during a burst makes FSEvents drop events."""
        a = self.write("a.md", "# A\n\n[[n7]]\n")
        self.handler._index_file(a)              # the resolver is built
        calls = []
        real_ignore, real_indexable = self.handler._should_ignore, self.handler.indexer.is_indexable
        self.handler._should_ignore = lambda p: (calls.append(p), real_ignore(p))[1]
        self.handler.indexer.is_indexable = lambda p: (calls.append(p), real_indexable(p))[1]
        new = [self.write(f"n{i}.md", "# N\n\nt\n") for i in range(20)]
        for f in new:
            self.handler.on_created(event(f))
            self.handler.on_modified(event(f))
        gone = new[3]; gone.unlink(); self.handler.on_deleted(event(gone))
        self.assertEqual(calls, [], "pattern matching must not run in the event handler")
        self.handler.debouncer.cancel_all()
        self.handler._index_file(a)
        self.assertEqual(self.links("a.md"), ["n7.md"])
        self.assertNotIn("n3.md", self.handler._get_resolver().paths)

    def test_directory_event_forces_a_rebuild(self):
        a = self.write("a.md", "# A\n\n[[m]]\n")
        self.handler._index_file(a)
        self.write("newdir/m.md", "# M\n\nt\n")  # the file appeared without an event of its own
        self.handler.on_created(event(self.vault / "newdir", is_directory=True))
        self.handler._index_file(a)
        self.assertEqual(self.links("a.md"), ["newdir/m.md"])
        self.assertEqual(self.walks, 2)


class SingleWorker(unittest.TestCase):
    def run_burst(self, n, delay=0.05, work=0.01):
        d = DebouncedHandler(delay=delay)
        lock = threading.Lock()
        state = {"now": 0, "peak": 0, "done": []}
        base_threads = threading.active_count()
        peak_threads = [base_threads]

        def cb(i):
            with lock:
                state["now"] += 1
                state["peak"] = max(state["peak"], state["now"])
            time.sleep(work)
            with lock:
                state["now"] -= 1
                state["done"].append(i)

        for i in range(n):
            d.debounce(f"k{i}", cb, i)
            peak_threads[0] = max(peak_threads[0], threading.active_count())
        deadline = time.time() + 30
        while len(state["done"]) < n and time.time() < deadline:
            time.sleep(0.01)
        d.cancel_all()
        return state, peak_threads[0] - base_threads

    def test_burst_of_events_runs_callbacks_one_at_a_time(self):
        state, extra_threads = self.run_burst(60)
        self.assertEqual(sorted(state["done"]), list(range(60)), "every event is handled")
        self.assertEqual(state["peak"], 1, "one callback runs at a time")
        self.assertLessEqual(extra_threads, 1, "one worker thread for the whole burst")

    def test_rescheduled_key_runs_after_keys_scheduled_before_it(self):
        d = DebouncedHandler(delay=0.2)
        got = []
        d.debounce("a", got.append, "a1")
        time.sleep(0.05)
        d.debounce("b", got.append, "b")
        time.sleep(0.05)
        d.debounce("a", got.append, "a2")
        time.sleep(0.6)
        self.assertEqual(got, ["b", "a2"])

    def test_repeated_events_for_one_key_run_once_with_last_args(self):
        d = DebouncedHandler(delay=0.1)
        got = []
        for i in range(5):
            d.debounce("same", got.append, i)
            time.sleep(0.01)
        time.sleep(0.5)
        self.assertEqual(got, [4])

    def test_callback_waits_for_the_debounce_delay(self):
        d = DebouncedHandler(delay=0.3)
        got = []
        t0 = time.monotonic()
        d.debounce("k", lambda: got.append(time.monotonic() - t0))
        time.sleep(0.15)
        self.assertEqual(got, [], "nothing runs before the delay")
        time.sleep(0.5)
        self.assertEqual(len(got), 1)
        self.assertGreaterEqual(got[0], 0.3)

    def test_cancel_all_drops_pending_callbacks(self):
        d = DebouncedHandler(delay=0.2)
        got = []
        for i in range(5):
            d.debounce(f"k{i}", got.append, i)
        d.cancel_all()
        time.sleep(0.5)
        self.assertEqual(got, [])

    def test_failing_callback_does_not_stop_the_worker(self):
        d = DebouncedHandler(delay=0.05)
        got = []

        def boom():
            raise RuntimeError("x")

        d.debounce("a", boom)
        time.sleep(0.2)
        d.debounce("b", got.append, 1)
        time.sleep(0.3)
        self.assertEqual(got, [1])


if __name__ == "__main__":
    unittest.main(verbosity=2)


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

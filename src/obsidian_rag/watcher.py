"""File watcher daemon for auto-indexing Obsidian notes."""

from __future__ import annotations

import logging
import logging.handlers
import os
import signal
import subprocess
import sys
import threading
import time

import setproctitle
from collections import deque
from pathlib import Path
from typing import Callable, Optional

# Log rotation settings
MAX_LOG_BYTES = 10 * 1024 * 1024  # 10 MB per log file
LOG_BACKUP_COUNT = 3  # Keep 3 rotated files

import httpx
from watchdog.events import FileSystemEvent, FileSystemEventHandler
from watchdog.observers import Observer
from watchdog.observers.api import BaseObserver

from .config import load_config
from .indexer import chunk_markdown, create_embedder, Embedder, VaultIndexer, IndexerConfig
from .store import VectorStore

# Retry configuration
MAX_RETRIES = 3
RETRY_DELAY = 30  # seconds
HEALTH_CHECK_INTERVAL = 60  # seconds

# Load config for defaults
_config = load_config()

DEFAULT_VAULT_PATH = _config.vault_path or os.environ.get(
    "OBSIDIAN_RAG_VAULT", ""
)
DEFAULT_DATA_PATH = _config.get_data_path()
DEFAULT_PROVIDER = _config.provider
DEFAULT_OLLAMA_URL = _config.ollama_url
DEFAULT_LMSTUDIO_URL = _config.lmstudio_url
DEFAULT_OLLAMA_API_KEY: Optional[str] = _config.get_ollama_api_key()
DEFAULT_LMSTUDIO_API_KEY: Optional[str] = _config.get_lmstudio_api_key()
DEFAULT_MODEL: Optional[str] = getattr(_config, f"{_config.provider}_model", None)
DEFAULT_DEBOUNCE = float(os.environ.get("OBSIDIAN_RAG_DEBOUNCE", "2.0"))

logger = logging.getLogger(__name__)

# When a process reads file events too slowly, macOS drops the
# rest and says so with one event flagged MustScanSubDirs. watchdog's FSEvents
# emitter ignores that flag, so the changes vanish without a trace. The emitter
# below turns the flag into watchdog's own EventsLostEvent, and
# NoteEventHandler.on_events_lost catches up from disk. The same scan runs at
# start, for changes made while the watcher was not running.
RESCAN_KEY = "\0rescan"  # debounce key of the catch-up scan; not a file path

# Observer the watcher starts: the drop-aware one where FSEvents is available.
make_observer: Callable[[], BaseObserver] = Observer

try:
    from watchdog.events import EventsLostEvent
    from watchdog.observers.api import DEFAULT_OBSERVER_TIMEOUT
    from watchdog.observers.fsevents import FSEventsEmitter, FSEventsObserver
except ImportError:  # not macOS, or a watchdog without EventsLostEvent
    pass
else:
    class DropAwareEmitter(FSEventsEmitter):
        """FSEvents emitter that reports events dropped by the system."""

        def queue_events(self, timeout, events):
            if any(e.must_scan_subdirs or e.is_user_dropped or e.is_kernel_dropped for e in events):
                self.queue_event(EventsLostEvent(self.watch.path, is_directory=True))
            super().queue_events(timeout, events)

    class DropAwareObserver(FSEventsObserver):
        """FSEventsObserver that uses DropAwareEmitter."""

        def __init__(self):
            BaseObserver.__init__(self, DropAwareEmitter, timeout=DEFAULT_OBSERVER_TIMEOUT)

    make_observer = DropAwareObserver


def _change_stamp(path: Path) -> float:
    """Latest change of a file: its content (mtime) or a rename/replace (ctime)."""
    st = path.stat()
    return max(st.st_mtime, st.st_ctime)


def check_ollama_health(
    ollama_url: str = "http://localhost:11434",
    api_key: Optional[str] = None,
) -> bool:
    """Check if Ollama is running and accessible."""
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    try:
        response = httpx.get(f"{ollama_url}/api/tags", timeout=5.0, headers=headers)
        return response.status_code == 200
    except Exception:
        return False


def send_notification(title: str, message: str):
    """Send a macOS notification."""
    try:
        subprocess.run(
            [
                "osascript",
                "-e",
                f'display notification "{message}" with title "{title}"',
            ],
            check=False,
            capture_output=True,
        )
    except Exception:
        pass  # Notifications are best-effort


class RetryQueue:
    """Queue for files that failed to index."""

    def __init__(self, max_retries: int = MAX_RETRIES):
        self.max_retries = max_retries
        self._queue: deque[tuple[Path, int]] = deque()
        self._lock = threading.Lock()

    def add(self, path: Path):
        """Add a file to the retry queue."""
        with self._lock:
            # Check if already in queue
            for queued_path, _ in self._queue:
                if queued_path == path:
                    return
            self._queue.append((path, 0))
            logger.info(f"Added to retry queue: {path}")

    def get_next(self) -> Optional[tuple[Path, int]]:
        """Get the next file to retry, if any."""
        with self._lock:
            if not self._queue:
                return None
            return self._queue.popleft()

    def requeue(self, path: Path, attempts: int):
        """Re-add a file with incremented attempt count."""
        with self._lock:
            if attempts < self.max_retries:
                self._queue.append((path, attempts + 1))
                logger.info(f"Re-queued {path} (attempt {attempts + 1}/{self.max_retries})")
            else:
                logger.error(f"Max retries exceeded for {path}")
                send_notification(
                    "Obsidian RAG Error",
                    f"Failed to index: {path.name}"
                )

    def is_empty(self) -> bool:
        """Check if the queue is empty."""
        with self._lock:
            return len(self._queue) == 0


class DebouncedHandler:
    """Debounces file events to avoid processing rapid successive changes.

    One worker thread runs the callbacks one at a time. The
    original started a threading.Timer per file, so a burst of N changed
    files (git pull, mass edit) ran N callbacks at once on a shared HTTP
    client and SQLite connection.
    """

    def __init__(self, delay: float = 2.0):
        self.delay = delay
        # key -> (due time, callback, args)
        self._pending: dict[str, tuple] = {}
        self._cond = threading.Condition()
        self._worker: Optional[threading.Thread] = None

    def debounce(self, key: str, callback, *args):
        """Schedule a callback after delay, replacing any pending call for the same key."""
        with self._cond:
            # Re-inserting moves the key to the end: with one delay for all,
            # insertion order is due-time order and the first item is next.
            self._pending.pop(key, None)
            self._pending[key] = (time.monotonic() + self.delay, callback, args)
            if self._worker is None or not self._worker.is_alive():
                self._worker = threading.Thread(
                    target=self._run, name="debounce-worker", daemon=True
                )
                self._worker.start()
            if len(self._pending) == 1:
                self._cond.notify()  # the worker only sleeps untimed when idle

    def _run(self):
        """Run due callbacks in due-time order, one at a time."""
        while True:
            with self._cond:
                while True:
                    if not self._pending:
                        self._cond.wait()
                        continue
                    key = next(iter(self._pending))
                    due, callback, args = self._pending[key]
                    wait = due - time.monotonic()
                    if wait <= 0:
                        del self._pending[key]
                        break
                    self._cond.wait(timeout=wait)
            try:
                callback(*args)
            except Exception as e:
                logger.error(f"Error in debounced callback for {key}: {e}")

    def cancel_all(self):
        """Drop all pending callbacks."""
        with self._cond:
            self._pending.clear()


class NoteEventHandler(FileSystemEventHandler):
    """Handles file system events for Obsidian notes."""

    def __init__(
        self,
        vault_path: Path,
        embedder: Embedder,
        store: VectorStore,
        debounce_delay: float = 2.0,
        exclude_patterns: Optional[list[str]] = None,
        retry_queue: Optional[RetryQueue] = None,
        indexer_config: Optional[IndexerConfig] = None,
    ):
        super().__init__()
        self.vault_path = vault_path
        self.embedder = embedder
        self.store = store
        self.debouncer = DebouncedHandler(delay=debounce_delay)
        self.retry_queue = retry_queue
        self.exclude_patterns = exclude_patterns or [
            "attachments/**",
            ".obsidian/**",
            ".trash/**",
            ".venv/**",
            "node_modules/**",
            "__pycache__/**",
            "*.egg-info/**",
            "build/**",
            "dist/**",
            ".git/**",
        ]
        self.indexer = VaultIndexer(
            vault_path=vault_path,
            embedder=embedder,
            exclude_patterns=self.exclude_patterns,
            config=indexer_config,
        )
        # the watcher must honour extra_exclude_patterns merged by the indexer
        self.exclude_patterns = self.indexer.exclude_patterns
        # the link resolver is built once and kept current from
        # file events; the original rebuilt it (a full vault walk) per file.
        # Event handlers only record the path: any real work there slows event
        # intake, and FSEvents drops events for a slow consumer.
        self._resolver = None
        self._resolver_gen = 0        # bumped when the cached resolver is stale
        self._resolver_built_gen = -1
        self._resolver_dirty: set[Path] = set()  # paths to re-check on next use
        self._resolver_lock = threading.Lock()
        self._resolver_build_lock = threading.Lock()  # one build at a time

    def _get_resolver(self):
        """Return the cached link resolver, brought up to date."""
        with self._resolver_build_lock:
            with self._resolver_lock:
                resolver = self._resolver
                gen = self._resolver_gen
                fresh = resolver is not None and self._resolver_built_gen == gen
            if not fresh:
                resolver = self.indexer.build_resolver()
            with self._resolver_lock:
                dirty, self._resolver_dirty = self._resolver_dirty, set()
            for path in dirty:
                self._resolver_refresh(resolver, path)
            with self._resolver_lock:
                self._resolver = resolver
                self._resolver_built_gen = gen
            return resolver

    def _resolver_refresh(self, resolver, path: Path):
        """Make one path's presence in the resolver match the file system."""
        try:
            rel_path = path.relative_to(self.vault_path)
        except ValueError:
            return
        if (
            path.exists()
            and not self._should_ignore(path)
            and self.indexer.is_indexable(rel_path)
        ):
            resolver.add(str(rel_path))
        else:
            resolver.discard(str(rel_path))

    def _invalidate_resolver(self):
        """Force a rebuild on next use (directory-level changes)."""
        with self._resolver_lock:
            self._resolver_gen += 1

    def _resolver_mark(self, path: Path):
        """Note that a file appeared or went away; checked on next use."""
        if path.suffix == ".md":
            with self._resolver_lock:
                self._resolver_dirty.add(path)

    def _should_ignore(self, path: Path) -> bool:
        """Check if a path should be ignored based on exclude patterns."""
        if not path.suffix == ".md":
            return True

        # Ignore Obsidian temp/recovery files (pattern: .!NNNNN!filename.md)
        if path.name.startswith(".!") and "!" in path.name[2:]:
            return True

        try:
            rel_path = path.relative_to(self.vault_path)
        except ValueError:
            return True

        for pattern in self.exclude_patterns:
            if rel_path.match(pattern):
                return True

        return False

    def _get_relative_path(self, path: Path) -> str:
        """Get the path relative to the vault root."""
        return str(path.relative_to(self.vault_path))

    def _index_file(self, path: Path, raise_on_error: bool = False):
        """Index or re-index a single file."""
        if self._should_ignore(path):
            return

        # Check file exists before attempting to index (avoids retry loops for deleted files)
        if not path.exists():
            return

        rel_path = self._get_relative_path(path)
        logger.info(f"Indexing: {rel_path}")
        # a file can reach indexing without a create event (coalesced events)
        self._resolver_mark(path)

        try:
            # Index the file first, then swap its chunks (the
            # original deleted the old chunks before embedding, so a failed
            # or interrupted embedding left the note out of the index).
            stamp = _change_stamp(path)
            results = self.indexer.index_file(path)
            self.store.delete_by_file(rel_path)
            if results:
                chunks, embeddings = zip(*results)
                self.store.upsert_batch(list(chunks), list(embeddings))
                logger.info(f"Indexed {len(chunks)} chunks from {rel_path}")

            # Refresh the file's outgoing link edges
            self.store.replace_links(
                rel_path, sorted(self.indexer.file_links(path, self._get_resolver()))
            )
            self.store.set_file_stamp(rel_path, stamp)
        except Exception as e:
            logger.error(f"Error indexing {rel_path}: {e}")
            # During a retry, let the caller requeue with an incremented attempt
            # count instead of re-adding at attempt 0 (which looped forever)
            if raise_on_error:
                raise
            # Add to retry queue if available
            if self.retry_queue:
                self.retry_queue.add(path)

    def _delete_file(self, path: Path):
        """Remove a file from the index."""
        if not path.suffix == ".md":
            return

        try:
            rel_path = self._get_relative_path(path)
        except ValueError:
            return

        logger.info(f"Removing from index: {rel_path}")
        try:
            self.store.delete_by_file(rel_path)
            self.store.delete_file_stamp(rel_path)
        except Exception as e:
            logger.error(f"Error removing {rel_path}: {e}")

    def on_events_lost(self, event: FileSystemEvent):
        """The system dropped file events: catch up from disk."""
        logger.warning("File events were dropped by the system; rescanning the vault")
        self.request_rescan()

    def request_rescan(self):
        """Have the worker compare the vault with the index."""
        self.debouncer.debounce(RESCAN_KEY, self._rescan)

    def _index_is_current(self, path: Path, rel_path: str) -> bool:
        """True if the file's chunks in the index match its content, without embedding."""
        try:
            content = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            return False
        return self.store.has_same_chunks(
            rel_path, chunk_markdown(content, rel_path, config=self.indexer.config)
        )

    def _rescan(self):
        """Queue files changed since they were indexed; drop index entries of deleted files."""
        if not self.vault_path.is_dir():
            return
        indexed = self.store.indexed_files()
        stamps = self.store.file_stamps()
        on_disk = set()
        queued = adopted = removed = 0
        for path in self.indexer.iter_markdown_files():
            rel_path = self._get_relative_path(path)
            on_disk.add(rel_path)
            try:
                stamp = _change_stamp(path)
            except OSError:
                continue
            if rel_path in indexed:
                known = stamps.get(rel_path)
                if known == stamp:
                    continue  # indexed in its current state
                # Indexed by something that keeps no stamps (the CLI, an
                # unpatched watcher): compare the content instead.
                if known is None and self._index_is_current(path, rel_path):
                    self.store.set_file_stamp(rel_path, stamp)
                    adopted += 1
                    continue
            self._resolver_mark(path)
            self.debouncer.debounce(str(path), self._index_file, path)
            queued += 1
        for rel_path in (indexed | set(stamps)) - on_disk:
            path = self.vault_path / rel_path
            if not path.exists():
                self._resolver_mark(path)
                self._delete_file(path)
                removed += 1
        logger.info(
            f"Rescan: {queued} files queued, {removed} removed from the index, "
            f"{adopted} verified by content"
        )

    def on_created(self, event: FileSystemEvent):
        """Handle file creation."""
        if event.is_directory:
            self._invalidate_resolver()
            return
        src_path = event.src_path
        if isinstance(src_path, bytes):
            src_path = src_path.decode()
        path = Path(src_path)
        self._resolver_mark(path)
        self.debouncer.debounce(str(path), self._index_file, path)

    def on_modified(self, event: FileSystemEvent):
        """Handle file modification."""
        if event.is_directory:
            return
        src_path = event.src_path
        if isinstance(src_path, bytes):
            src_path = src_path.decode()
        path = Path(src_path)
        self.debouncer.debounce(str(path), self._index_file, path)

    def on_deleted(self, event: FileSystemEvent):
        """Handle file deletion."""
        if event.is_directory:
            self._invalidate_resolver()
            return
        src_path = event.src_path
        if isinstance(src_path, bytes):
            src_path = src_path.decode()
        path = Path(src_path)
        self._resolver_mark(path)
        # No need to debounce deletes
        self._delete_file(path)

    def on_moved(self, event: FileSystemEvent):
        """Handle file move/rename."""
        if event.is_directory:
            self._invalidate_resolver()
            return

        # Delete old location
        src_path = event.src_path
        if isinstance(src_path, bytes):
            src_path = src_path.decode()
        old_path = Path(src_path)
        self._resolver_mark(old_path)
        self._delete_file(old_path)

        # Index new location
        dest_path = getattr(event, "dest_path", None)
        if dest_path:
            if isinstance(dest_path, bytes):
                dest_path = dest_path.decode()
            new_path = Path(dest_path)
            self._resolver_mark(new_path)
            self.debouncer.debounce(str(new_path), self._index_file, new_path)

    def shutdown(self):
        """Clean up resources."""
        self.debouncer.cancel_all()


class VaultWatcher:
    """Watches an Obsidian vault for changes and auto-indexes."""

    def __init__(
        self,
        vault_path: str = DEFAULT_VAULT_PATH,
        data_path: str = DEFAULT_DATA_PATH,
        provider: str = DEFAULT_PROVIDER,
        ollama_url: str = DEFAULT_OLLAMA_URL,
        lmstudio_url: str = DEFAULT_LMSTUDIO_URL,
        ollama_api_key: Optional[str] = DEFAULT_OLLAMA_API_KEY,
        lmstudio_api_key: Optional[str] = DEFAULT_LMSTUDIO_API_KEY,
        model: Optional[str] = DEFAULT_MODEL,
        debounce_delay: float = DEFAULT_DEBOUNCE,
    ):
        self.vault_path = Path(vault_path)
        self.provider = provider
        self.ollama_url = ollama_url
        self.ollama_api_key = ollama_api_key

        # Set OpenAI API key from config if needed
        if provider == "openai" and _config.openai_api_key:
            os.environ["OPENAI_API_KEY"] = _config.openai_api_key

        # Determine correct base_url and api_key based on provider
        if provider == "ollama":
            base_url = ollama_url
            api_key = ollama_api_key
            # Health check for Ollama before starting
            if not check_ollama_health(ollama_url, api_key):
                logger.warning("Ollama is not running! Waiting for it to start...")
                send_notification("Obsidian RAG", "Waiting for Ollama to start...")
                self._wait_for_ollama(ollama_url, api_key=api_key)
        elif provider == "lmstudio":
            base_url = lmstudio_url
            api_key = lmstudio_api_key
        else:
            base_url = None
            api_key = None

        self.embedder = create_embedder(provider=provider, model=model, base_url=base_url, api_key=api_key)
        self.store = VectorStore(data_path=data_path)
        # Raises if the index was built with another model than the configured one.
        self.store.bind_embedding_model(self.embedder.model_id)
        self.debounce_delay = debounce_delay
        self.retry_queue = RetryQueue()

        self._observer: Optional[BaseObserver] = None
        self._handler: Optional[NoteEventHandler] = None
        self._running = False
        self._health_thread: Optional[threading.Thread] = None

    def _wait_for_ollama(self, ollama_url: str, timeout: int = 300, api_key: Optional[str] = None):
        """Wait for Ollama to become available."""
        start = time.time()
        while time.time() - start < timeout:
            if check_ollama_health(ollama_url, api_key):
                logger.info("Ollama is now available!")
                return
            time.sleep(5)
        raise RuntimeError(f"Ollama did not start within {timeout} seconds")

    def _health_check_loop(self):
        """Periodically check embedding service health and process retry queue."""
        while self._running:
            time.sleep(HEALTH_CHECK_INTERVAL)

            if not self._running:
                break

            # Check health
            if self.provider == "ollama" and not check_ollama_health(self.ollama_url, self.ollama_api_key):
                logger.warning("Ollama health check failed!")
                send_notification("Obsidian RAG", "Ollama is not responding")
                continue

            # Process retry queue: one pass over the items queued right now, so
            # requeued failures wait for the next health check
            for _ in range(len(self.retry_queue._queue)):
                item = self.retry_queue.get_next()
                if item is None:
                    break

                path, attempts = item
                try:
                    if self._handler:
                        self._handler._index_file(path, raise_on_error=True)
                    time.sleep(0.5)
                except Exception as e:
                    logger.error(f"Retry failed for {path}: {e}")
                    self.retry_queue.requeue(path, attempts)

    def start(self):
        """Start watching the vault."""
        if self._running:
            return

        logger.info(f"Starting watcher for vault: {self.vault_path}")
        logger.info(f"Debounce delay: {self.debounce_delay}s")
        logger.info(f"Provider: {self.provider}")

        self._handler = NoteEventHandler(
            vault_path=self.vault_path,
            embedder=self.embedder,
            store=self.store,
            debounce_delay=self.debounce_delay,
            retry_queue=self.retry_queue,
            indexer_config=_config.indexer,
        )

        observer = make_observer()
        observer.schedule(self._handler, str(self.vault_path), recursive=True)
        observer.start()
        self._observer = observer
        self._running = True
        # Pick up changes made while the watcher was not running.
        self._handler.request_rescan()

        # Start health check thread
        self._health_thread = threading.Thread(target=self._health_check_loop, daemon=True)
        self._health_thread.start()

        logger.info("Watcher started. Press Ctrl+C to stop.")

    def stop(self):
        """Stop watching the vault."""
        if not self._running:
            return

        logger.info("Stopping watcher...")

        if self._handler:
            self._handler.shutdown()

        if self._observer:
            self._observer.stop()
            self._observer.join(timeout=5)

        self.embedder.close()
        self._running = False

        logger.info("Watcher stopped.")

    def run_forever(self):
        """Run the watcher until interrupted."""
        self.start()

        # Set up signal handlers
        def signal_handler(signum, frame):
            logger.info(f"Received signal {signum}")
            self.stop()
            sys.exit(0)

        signal.signal(signal.SIGINT, signal_handler)
        signal.signal(signal.SIGTERM, signal_handler)

        try:
            while self._running:
                time.sleep(1)
        except KeyboardInterrupt:
            pass
        finally:
            self.stop()


def _setup_logging():
    """Configure logging with rotation when running as a service."""
    log_format = "%(asctime)s - %(levelname)s - %(message)s"
    date_format = "%Y-%m-%d %H:%M:%S"

    # Check if we're running as a service (stderr redirected to file)
    log_dir = Path.home() / "Library" / "Logs" / "obsidian-notes-rag"

    if not sys.stderr.isatty() and log_dir.exists():
        # Running as service - use rotating file handler
        log_file = log_dir / "watcher.log"
        handler = logging.handlers.RotatingFileHandler(
            log_file,
            maxBytes=MAX_LOG_BYTES,
            backupCount=LOG_BACKUP_COUNT,
        )
        handler.setFormatter(logging.Formatter(log_format, date_format))

        root_logger = logging.getLogger()
        root_logger.setLevel(logging.INFO)
        root_logger.addHandler(handler)

        # Note: We intentionally don't add a StreamHandler when running as a service.
        # launchd captures stderr to watcher.err without rotation, which can grow unbounded.
    else:
        # Interactive mode - simple console logging
        logging.basicConfig(
            level=logging.INFO,
            format=log_format,
            datefmt=date_format,
        )


def run_watcher(
    vault_path: str = DEFAULT_VAULT_PATH,
    data_path: str = DEFAULT_DATA_PATH,
    provider: str = DEFAULT_PROVIDER,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    lmstudio_url: str = DEFAULT_LMSTUDIO_URL,
    ollama_api_key: Optional[str] = DEFAULT_OLLAMA_API_KEY,
    lmstudio_api_key: Optional[str] = DEFAULT_LMSTUDIO_API_KEY,
    model: Optional[str] = DEFAULT_MODEL,
    debounce: float = DEFAULT_DEBOUNCE,
):
    """Run the vault watcher (entry point for CLI)."""
    # Set process title for Activity Monitor visibility
    setproctitle.setproctitle("obsidian-notes-rag")

    # Configure logging with rotation support
    _setup_logging()

    watcher = VaultWatcher(
        vault_path=vault_path,
        data_path=data_path,
        provider=provider,
        ollama_url=ollama_url,
        lmstudio_url=lmstudio_url,
        ollama_api_key=ollama_api_key,
        lmstudio_api_key=lmstudio_api_key,
        model=model,
        debounce_delay=debounce,
    )
    watcher.run_forever()


if __name__ == "__main__":
    run_watcher()

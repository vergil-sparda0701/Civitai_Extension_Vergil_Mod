"""
civitai/watcher.py
──────────────────
Watches all model directories for new or modified model files and
automatically fetches their Civitai metadata.

Design:
  • Uses watchdog (FileSystemEventHandler + Observer) for real-time FS events.
  • New files go into a debounce dict: we wait DEBOUNCE_SECONDS after the
    *last* write event before processing, so we don't hit the API while a
    large file is still being downloaded.
  • A single daemon worker thread drains the queue sequentially so we never
    fire concurrent API calls for the same file.
  • If watchdog is unavailable (import error) the module falls back to a
    periodic polling loop with the same debounce logic.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Callable, Dict, Set

import civitai.lib as civitai

# Extensions we care about
MODEL_EXTS: Set[str] = {'.safetensors', '.ckpt', '.pt', '.bin'}

# How long (seconds) to wait after the last write event before processing
DEBOUNCE_SECONDS = 10

# How often the polling fallback checks for new/changed files (seconds)
POLL_INTERVAL = 30

# ── Internal state ────────────────────────────────────────────────────────────

# filepath → timestamp of last seen event
_pending: Dict[str, float] = {}
_pending_lock = threading.Lock()

# Set of paths already processed in this session (avoids re-doing on restart
# — the "already has info/preview" guard in fetch_metadata_for_file is the
# real gate, but this saves hashing time)
_processed: Set[str] = set()

_worker_event = threading.Event()
_stop_event = threading.Event()

# Callbacks registered by the UI to receive status updates
_status_callbacks: list[Callable[[str], None]] = []


def register_status_callback(fn: Callable[[str], None]) -> None:
    _status_callbacks.append(fn)


def _notify(msg: str) -> None:
    civitai.log(msg)
    for cb in _status_callbacks:
        try:
            cb(msg)
        except Exception:
            pass


def _enqueue(filepath: str) -> None:
    """Add / refresh a file in the debounce pending dict."""
    with _pending_lock:
        _pending[filepath] = time.time()
    _worker_event.set()


def _worker() -> None:
    """Background thread: process debounced file events."""
    while not _stop_event.is_set():
        _worker_event.wait(timeout=DEBOUNCE_SECONDS + 1)
        _worker_event.clear()

        now = time.time()
        ready = []
        with _pending_lock:
            for path, ts in list(_pending.items()):
                if now - ts >= DEBOUNCE_SECONDS:
                    ready.append(path)
                    del _pending[path]

        for filepath in ready:
            if filepath in _processed:
                continue
            p = Path(filepath)
            if not p.is_file() or p.suffix.lower() not in MODEL_EXTS:
                continue
            # Skip tiny files — probably still downloading
            try:
                if p.stat().st_size < 1024 * 10:   # < 10 KB  → skip
                    _enqueue(filepath)               # re-queue for later
                    continue
            except OSError:
                continue

            _notify(f'New model detected: {p.name} — fetching metadata…')
            try:
                wrote = civitai.fetch_metadata_for_file(filepath)
                if wrote:
                    _notify(f'Metadata ready for {p.name}')
                else:
                    _notify(f'No new metadata for {p.name}')
            except Exception as exc:
                _notify(f'Error processing {p.name}: {exc}')

            _processed.add(filepath)


# ── watchdog-based observer ───────────────────────────────────────────────────

def _start_watchdog(dirs: list[str]) -> bool:
    """Try to start a watchdog Observer. Returns False if watchdog unavailable."""
    try:
        from watchdog.observers import Observer
        from watchdog.events import FileSystemEventHandler, FileCreatedEvent, FileModifiedEvent
    except ImportError:
        return False

    class _Handler(FileSystemEventHandler):
        def on_created(self, event):
            if not event.is_directory:
                _enqueue(event.src_path)

        def on_modified(self, event):
            if not event.is_directory:
                _enqueue(event.src_path)

        # Handle moves/renames (e.g. browser downloads create temp file then rename)
        def on_moved(self, event):
            if not event.is_directory:
                _enqueue(event.dest_path)

    handler = _Handler()
    observer = Observer()
    for d in dirs:
        p = Path(d)
        if p.is_dir():
            observer.schedule(handler, str(p), recursive=True)
            civitai.log(f'Watching: {p}')

    observer.daemon = True
    observer.start()
    civitai.log('Watchdog observer started (real-time detection)')
    return True


# ── polling fallback ──────────────────────────────────────────────────────────

def _start_polling(dirs: list[str]) -> None:
    """Fallback: periodically scan dirs for files newer than last poll."""
    # Snapshot: path → mtime at startup
    seen: Dict[str, float] = {}

    for d in dirs:
        p = Path(d)
        if not p.is_dir():
            continue
        for f in p.rglob('*'):
            if f.is_file() and f.suffix.lower() in MODEL_EXTS:
                try:
                    seen[str(f)] = f.stat().st_mtime
                except OSError:
                    pass

    def _poll():
        nonlocal seen
        while not _stop_event.is_set():
            time.sleep(POLL_INTERVAL)
            for d in dirs:
                p = Path(d)
                if not p.is_dir():
                    continue
                for f in p.rglob('*'):
                    if not f.is_file() or f.suffix.lower() not in MODEL_EXTS:
                        continue
                    try:
                        mtime = f.stat().st_mtime
                    except OSError:
                        continue
                    key = str(f)
                    if key not in seen or seen[key] != mtime:
                        seen[key] = mtime
                        _enqueue(key)

    t = threading.Thread(target=_poll, daemon=True, name='civitai-poll')
    t.start()
    civitai.log(f'Polling fallback started (interval={POLL_INTERVAL}s)')


# ── Public API ────────────────────────────────────────────────────────────────

def start(dirs: list[str]) -> None:
    """Start the file watcher and background worker for the given directories."""
    if not dirs:
        return

    # Worker thread
    worker = threading.Thread(target=_worker, daemon=True, name='civitai-worker')
    worker.start()

    # Prefer watchdog; fall back to polling
    if not _start_watchdog(dirs):
        civitai.log('watchdog not available — using polling fallback')
        _start_polling(dirs)


def stop() -> None:
    """Signal the worker to stop (called on WebUI shutdown)."""
    _stop_event.set()
    _worker_event.set()

"""Shared helpers for the robust HTTP downloaders in this folder.

Used by download_windsat.py, download_gwp.py and validation/download_mod44w.py. Each file is handled as one task:

  - the local file exists and passes `validate(path)` -> skipped;
  - the local file exists but fails validation      -> deleted and downloaded again;
  - the server answers 404                          -> "missing on server" (no retry);
  - transient network error (timeout, connection error or truncated transfer, HTTP 5xx
    or 429)                                         -> up to MAX_RETRIES retries with backoff
                                                       (2, 4, 8 s; for HTTP 429 "too many
                                                       requests", the server's Retry-After or
                                                       RATE_LIMIT_WAIT * 2**k s: 30, 60, 120 s);
  - downloaded file fails validation                -> retried only if the task has
                                                       retry_invalid=True (the default);
  - HTTP 401/403, or `validate` raising FatalDownloadError (e.g. an HTML login page
    instead of the data file)                       -> the whole run is aborted at once:
                                                       run_downloads raises FatalDownloadError;
  - any other error (other 4xx, local I/O, ...)     -> "failed", no retry.

Downloads are streamed to <name>.part, checked against Content-Length and validated
before being renamed (os.replace) to the final name, so a final file is always complete.
Tasks run in parallel on a thread pool; a summary and a report of missing/failed keys
(written to logs/) close the run.
"""

import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import requests

CHUNK_SIZE = 1024 * 1024  # 1 MB
TIMEOUT = 60  # seconds, for connect and for each read
MAX_RETRIES = 3  # retries after the first attempt
RATE_LIMIT_WAIT = 30  # s, first wait after an HTTP 429 (doubled at each retry)
MAX_RETRY_AFTER = 600  # s, cap on a server's Retry-After
LOG_DIR = Path(__file__).resolve().parents[1] / "logs"

_log_lock = threading.Lock()
_abort = threading.Event()   # set when a FatalDownloadError aborts the run
_thread_local = threading.local()
_session_factory = requests.Session


class FatalDownloadError(Exception):
    """An error that retries cannot fix and that affects every file (e.g. authentication).

    Raised by a `validate` function or for HTTP 401/403: run_downloads stops all downloads
    and re-raises it.
    """


class _TransientError(Exception):
    """A network error worth retrying. `wait` (s), if given, replaces the default backoff."""

    def __init__(self, msg, wait=None):
        super().__init__(msg)
        self.wait = wait


def _retry_after(resp, attempt):
    """Seconds to wait after an HTTP 429: the Retry-After header (seconds) or exponential backoff."""
    try:
        return min(float(resp.headers["Retry-After"]), MAX_RETRY_AFTER)
    except (KeyError, ValueError):
        return RATE_LIMIT_WAIT * 2 ** attempt


def setup_umask():
    """Group-writable files in the shared databases folders."""
    os.umask(0o002)


def log(msg):
    """Print a timestamped line; the lock keeps lines from different threads apart."""
    with _log_lock:
        print(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}", flush=True)


def set_session_factory(factory):
    """Use `factory()` instead of requests.Session() to create each thread's session.

    For servers that need authentication, e.g. earthaccess.get_requests_https_session
    for NASA Earthdata. Call it before run_downloads.
    """
    global _session_factory
    _session_factory = factory


def get_session():
    """One requests.Session per worker thread (sessions are not thread-safe)."""
    if not hasattr(_thread_local, "session"):
        _thread_local.session = _session_factory()
    return _thread_local.session


def remove_if_exists(path):
    try:
        os.remove(path)
    except FileNotFoundError:
        pass


def download_file(url, final_path, sleep, validate, invalid_msg="downloaded file is not valid",
                  retry_invalid=True):
    """Download url to final_path through a .part file.

    `validate(path) -> bool` is applied to the .part file before it is renamed; it may raise
    FatalDownloadError, which is propagated without retry. Only transient network errors
    (and, if retry_invalid, failed validation) are retried.
    Returns (status, nbytes) with status in {"downloaded", "missing", "failed"}.
    """
    part_path = final_path + ".part"
    name = os.path.basename(final_path)
    next_wait = None   # set by a 429 answer; else the default backoff
    for attempt in range(MAX_RETRIES + 1):
        if _abort.is_set():
            return "failed", 0
        if attempt > 0:
            wait = next_wait if next_wait is not None else 2 ** attempt  # 2, 4, 8 s
            next_wait = None
            log(f"{name}: retry {attempt}/{MAX_RETRIES} in {wait:.0f} s")
            time.sleep(wait)
        try:
            try:
                with get_session().get(url, stream=True, timeout=TIMEOUT) as resp:
                    if resp.status_code == 404:
                        return "missing", 0
                    if resp.status_code in (401, 403):
                        raise FatalDownloadError(f"{name}: HTTP {resp.status_code} from {resp.url}: "
                                                 f"authentication or authorization problem")
                    if resp.status_code == 429:
                        raise _TransientError("HTTP 429 (too many requests)", _retry_after(resp, attempt))
                    if resp.status_code >= 500:
                        raise _TransientError(f"HTTP {resp.status_code}")
                    resp.raise_for_status()
                    expected = resp.headers.get("Content-Length")
                    nbytes = 0
                    with open(part_path, "wb") as f:
                        for chunk in resp.iter_content(chunk_size=CHUNK_SIZE):
                            if _abort.is_set():
                                raise RuntimeError("run aborted")
                            f.write(chunk)
                            nbytes += len(chunk)
            except (requests.Timeout, requests.ConnectionError,
                    requests.exceptions.ChunkedEncodingError) as exc:
                raise _TransientError(f"{type(exc).__name__}: {exc}") from exc
            if expected is not None and nbytes != int(expected):
                raise _TransientError(f"size mismatch: got {nbytes} B, Content-Length {expected} B")
            if not validate(part_path):
                if not retry_invalid:
                    raise RuntimeError(invalid_msg)
                raise _TransientError(invalid_msg)
            os.replace(part_path, final_path)
            return "downloaded", nbytes
        except FatalDownloadError:
            remove_if_exists(part_path)
            raise
        except _TransientError as exc:
            next_wait = exc.wait
            remove_if_exists(part_path)
            log(f"{name}: attempt {attempt + 1}/{MAX_RETRIES + 1} failed: {exc}")
        except Exception as exc:
            remove_if_exists(part_path)
            log(f"{name}: failed (not retried): {type(exc).__name__}: {exc}")
            return "failed", 0
        finally:
            time.sleep(sleep)  # be polite to the server after every request
    return "failed", 0


def ensure_file(key, url, final_path, sleep, validate, invalid_msg="downloaded file is not valid",
                retry_invalid=True):
    """Skip, or (re)download, one file. Returns (key, status, nbytes, seconds).

    FatalDownloadError from `validate` (also on an existing local file) is propagated.
    """
    t0 = time.time()
    name = os.path.basename(final_path)
    remove_if_exists(final_path + ".part")  # leftover from an interrupted run

    if os.path.exists(final_path):
        if validate(final_path):
            return key, "skipped", 0, time.time() - t0
        log(f"{name}: local file is corrupt or truncated, deleting and downloading again")
        os.remove(final_path)

    status, nbytes = download_file(url, final_path, sleep, validate, invalid_msg, retry_invalid)
    return key, status, nbytes, time.time() - t0


def run_downloads(tasks, workers):
    """Run ensure_file for every task on a thread pool, logging each result as it finishes.

    `tasks` is a list of keyword-argument dicts for ensure_file (key, url, final_path,
    sleep, validate[, invalid_msg, retry_invalid]). Returns the list of (key, status, nbytes,
    seconds). On a FatalDownloadError, pending tasks are cancelled, running downloads stop
    at their next chunk, and the error is re-raised.
    """
    results = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(ensure_file, **t) for t in tasks]
        for done, fut in enumerate(as_completed(futures), start=1):
            try:
                key, status, nbytes, seconds = fut.result()
            except FatalDownloadError as exc:
                _abort.set()
                for f in futures:
                    f.cancel()
                log(f"ABORTING the run (no retries): {exc}")
                raise
            results.append((key, status, nbytes, seconds))
            if status == "missing":
                msg = "not available on server"
            elif status == "failed":
                msg = "FAILED (see the messages above)"
            elif status == "downloaded":
                msg = f"downloaded {nbytes / 1e6:.1f} MB in {seconds:.0f} s"
            else:
                msg = "skipped (already valid)"
            log(f"[{done}/{len(tasks)}] {key}: {msg}")
    return results


def summarize(results, start, end, report_prefix, elapsed, item="dates"):
    """Log the summary, write logs/<report_prefix>_<start>_<end>.txt and return the exit code.

    The exit code is 1 only if some download failed; keys missing on the server do not count.
    """
    counts = {"downloaded": 0, "skipped": 0, "missing": 0, "failed": 0}
    total_bytes = 0
    for _, status, nbytes, _ in results:
        counts[status] += 1
        total_bytes += nbytes
    missing = sorted(k for k, s, _, _ in results if s == "missing")
    failed = sorted(k for k, s, _, _ in results if s == "failed")

    log("=" * 60)
    log(f"Summary for {start} .. {end} ({elapsed / 3600:.2f} h)")
    log(f"  downloaded           : {counts['downloaded']}")
    log(f"  skipped (valid)      : {counts['skipped']}")
    log(f"  missing on server    : {counts['missing']}")
    log(f"  failed               : {counts['failed']}")
    log(f"  total downloaded     : {total_bytes / 1e9:.2f} GB")
    if missing:
        log(f"  missing {item}: {', '.join(str(k) for k in missing)}")
    if failed:
        log(f"  failed {item} : {', '.join(str(k) for k in failed)}")

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    report = LOG_DIR / f"{report_prefix}_{start}_{end}.txt"
    with open(report, "w") as f:
        f.write("# missing on server (404)\n")
        f.writelines(f"{k}\n" for k in missing)
        f.write("# failed\n")
        f.writelines(f"{k}\n" for k in failed)
    log(f"Missing/failed {item} written to {report}")

    return 1 if failed else 0

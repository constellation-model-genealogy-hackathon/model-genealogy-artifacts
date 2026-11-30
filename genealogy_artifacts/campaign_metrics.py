"""Small, bounded measurements for a single campaign runner."""

from collections import Counter, defaultdict, deque
from contextlib import contextmanager
from threading import Lock
from time import monotonic


class CampaignMetrics:
    def __init__(self):
        self.started = monotonic()
        self.counts = Counter()
        self.timings = defaultdict(lambda: [0, 0.0, deque(maxlen=4096)])
        self.queue = {}
        self.http_start = None
        self.http_last = None
        self.peak_queue_bytes = 0
        self.peak_queue_age_seconds = 0
        self.peak_wal_bytes = 0
        self.lock = Lock()

    def count(self, name, amount=1):
        with self.lock:
            self.counts[name] += amount

    def handoff(self):
        if self.http_start is None:
            self.http_start = monotonic()

    def http_completion(self, kind, completed_at):
        with self.lock:
            self.counts["http_completions"] += 1
            self.counts[f"{kind}_http_completions"] += 1
            self.http_last = max(self.http_last or 0, completed_at)

    def timing(self, name, seconds):
        with self.lock:
            timing = self.timings[name]
            timing[0] += 1
            timing[1] += seconds
            timing[2].append(seconds)

    @contextmanager
    def measure(self, name):
        start = monotonic()
        try:
            yield
        finally:
            self.timing(name, monotonic() - start)

    def queue_state(self, *, ingress, receipts, worker, batches, groups, oldest_since):
        with self.lock:
            age = monotonic() - oldest_since if oldest_since else 0
            self.queue = {
                "reserved_ingress_bytes": ingress,
                "durable_receipt_bytes": receipts,
                "worker_bytes": worker,
                "batch_pages": batches,
                "worker_groups": groups,
                "oldest_queue_seconds": age,
            }
            self.peak_queue_bytes = max(
                self.peak_queue_bytes, ingress + receipts + worker
            )
            self.peak_queue_age_seconds = max(self.peak_queue_age_seconds, age)

    def report(self, path):
        wal = path / "ledger.sqlite3-wal"
        try:
            wal_bytes = wal.stat().st_size
        except FileNotFoundError:
            wal_bytes = 0
        self.peak_wal_bytes = max(wal_bytes, self.peak_wal_bytes)
        with self.lock:
            elapsed = monotonic() - self.started
            timings = {}
            for name, (count, total, samples) in self.timings.items():
                sorted_samples = sorted(samples)
                timings[name] = {
                    "count": count,
                    "total_seconds": total,
                    "recent_p95_seconds": sorted_samples[
                        (95 * len(samples) - 1) // 100
                    ],
                }
            network_seconds = (
                self.http_last - self.http_start
                if self.http_last is not None and self.http_start is not None
                else 0
            )
            return {
                "elapsed_seconds": elapsed,
                "http_window_seconds": network_seconds,
                "http_completions_per_second": (
                    self.counts["http_completions"] / network_seconds
                    if network_seconds > 0
                    else 0
                ),
                "counts": dict(self.counts),
                "timings": timings,
                "queue": dict(self.queue),
                "peak_queue_bytes": self.peak_queue_bytes,
                "peak_sampled_queue_age_seconds": self.peak_queue_age_seconds,
                "wal_bytes": wal_bytes,
                "peak_sampled_wal_bytes": self.peak_wal_bytes,
            }

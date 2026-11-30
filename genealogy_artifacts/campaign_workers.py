"""Bounded CPU verification for receipts owned by the SQLite campaign writer."""

import json
import multiprocessing as mp
import os
import pickle
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import islice
from multiprocessing.connection import wait
from sqlite3 import Row
from tempfile import SpooledTemporaryFile
from typing import BinaryIO, NamedTuple

from .campaign_store import member_contexts, packed_result, stage_reply, store_verified
from .campaign_transport import ResultPage, finish_page
from .frozen import tokenize_responses
from .recipe import canonical
from .tokenization import encode_many, load_recipe_tokenizer

MIB = 1 << 20
GROUP_ROWS = 256
GROUP_BYTES = 4 * MIB
PAGE_WIRE_BYTES = 8 * MIB
# Allow the response envelope, normalized payloads, and the in-memory output spool.
PAGE_CREDIT = 3 * PAGE_WIRE_BYTES + MIB
RECEIPT_OVERHEAD = 128
WORKER_TIMEOUT = 120


class VerificationError(RuntimeError):
    pass


class Entry(NamedTuple):
    request_id: str
    row: str
    payload: str | None
    error: str | None
    context: int


def utf8_size(value):
    return len(value.encode("utf-8")) if value else 0


def live_wire_limit(route):
    return max(128 * 1024, 16 * 1024 + 128 * route["parameters"]["max_tokens"])


def verify_group(tokenizer, entries):
    # Only payloads that passed the common transport parser reach the tokenizer.
    valid = [
        (json.loads(entry.row), json.loads(entry.payload), entry.context)
        for entry in entries
        if entry.payload is not None
    ]
    checked = iter(tokenize_responses(tokenizer, valid))
    return [
        packed_result(
            next(checked) if entry.payload is not None else (entry.error, None)
        )
        for entry in entries
    ]


def _worker(pipe, config, cache, hashes, threads):
    with pipe:
        os.environ["RAYON_NUM_THREADS"] = str(threads)
        os.environ["TOKENIZERS_PARALLELISM"] = "true"
        try:
            if not (cache / config["student"]["tokenizer_revision"]).is_dir():
                raise ValueError("Verifier tokenizer cache is missing")
            tokenizer, actual = load_recipe_tokenizer(config, cache)
            if actual != hashes:
                raise ValueError("Verifier tokenizer differs from the campaign pin")
            list(encode_many(tokenizer, [("What is two plus three?", "5", None)]))
        except Exception as error:
            pipe.send(type(error).__name__)
            return
        pipe.send(None)
        while True:
            try:
                entries = pipe.recv()
            except EOFError:
                return
            if entries is None:
                return
            start = time.monotonic()
            result = verify_group(tokenizer, entries)
            pipe.send((result, time.monotonic() - start))


def _exchange(pipe, entries):
    try:
        pipe.send(entries)
        return pipe.recv()
    except (OSError, EOFError) as error:
        raise VerificationError("Verifier process lost its connection") from error


class SpawnVerifiers:
    """One relay and one outstanding job per child."""

    def __init__(self, count, config, cache, hashes):
        self.children = []
        self.relays = ThreadPoolExecutor(max_workers=count)
        context = mp.get_context("spawn")
        threads = max(1, min(8, len(os.sched_getaffinity(0))) // count)
        try:
            for _ in range(count):
                parent, child = context.Pipe()
                process = context.Process(
                    target=_worker,
                    args=(
                        child,
                        {"student": config["student"]},
                        cache,
                        hashes,
                        threads,
                    ),
                    daemon=True,
                )
                try:
                    process.start()
                except BaseException:
                    parent.close()
                    raise
                finally:
                    child.close()
                self.children.append((process, parent))
            self._warm()
        except BaseException:
            self.close(abort=True)
            raise

    def _warm(self):
        remaining = {pipe for _, pipe in self.children}
        deadline = time.monotonic() + WORKER_TIMEOUT
        try:
            while remaining:
                ready = wait(remaining, timeout=max(0, deadline - time.monotonic()))
                if not ready:
                    raise VerificationError("Timed out starting campaign verifiers")
                for pipe in ready:
                    error = pipe.recv()
                    if error:
                        raise VerificationError(
                            f"Verifier initialization failed ({error})"
                        )
                    remaining.remove(pipe)
        except (EOFError, OSError) as error:
            raise VerificationError("Verifier exited during initialization") from error

    def submit(self, index, entries):
        _, pipe = self.children[index]
        return self.relays.submit(_exchange, pipe, entries)

    def close(self, *, abort=False):
        if not abort:
            for _, pipe in self.children:
                try:
                    pipe.send(None)
                except OSError:
                    pass
        for process, _ in self.children:
            if abort and process.is_alive():
                process.terminate()
        deadline = time.monotonic() + 5
        for process, _ in self.children:
            process.join(max(0, deadline - time.monotonic()))
            if process.is_alive():
                process.kill()
                process.join()
        self.relays.shutdown(wait=True, cancel_futures=True)
        for process, pipe in self.children:
            pipe.close()
            process.close()


@dataclass
class PendingPage:
    job: Row
    page: ResultPage
    created: float
    spool: BinaryIO
    offset: int = 0


@dataclass
class Flight:
    index: int
    entries: list[Entry]
    page: PendingPage | None
    started: float
    bytes: int


class VerificationQueue:
    def __init__(
        self, db, path, count, byte_limit, config, cache, hashes, notify, metrics
    ):
        self.db, self.path, self.count = db, path, count
        self.notify, self.metrics = notify, metrics
        self.byte_limit = byte_limit
        self.worker_limit = byte_limit // 4
        self.ingress_limit = byte_limit - self.worker_limit
        self.ingress = 0
        self.receipts, self.recovering = db.execute(
            "SELECT COALESCE(SUM(length(CAST(payload AS BLOB)) + ?),0),COUNT(*) "
            "FROM requests WHERE state='received'",
            (RECEIPT_OVERHEAD,),
        ).fetchone()
        self.pages = {}
        self.flights = {}
        self.page_first = False
        self.receipt_times = {}
        self.recovery_started = time.monotonic() if self.recovering else None
        self.workers = SpawnVerifiers(count, config, cache, hashes)

    def close(self, *, abort=False):
        self.workers.close(abort=abort)
        for page in self.pages.values():
            page.spool.close()

    def remaining_ingress(self):
        return max(0, self.ingress_limit - self.ingress - self.receipts)

    def can_reserve(self, size):
        return size <= self.remaining_ingress()

    def capacity(self, single_operation_bytes):
        return self.remaining_ingress() // single_operation_bytes

    def reserve(self, size):
        self.ingress += size
        self.observe_bytes()

    def release(self, size):
        if size > self.ingress:
            raise VerificationError(
                "HTTP released verification bytes without a reservation"
            )
        self.ingress -= size

    def observe_bytes(self):
        worker_bytes = sum(job.bytes for job in self.flights.values())
        self.metrics.queue_state(
            ingress=self.ingress,
            receipts=self.receipts,
            worker=worker_bytes,
            batches=len(self.pages),
            groups=len(self.flights),
            oldest_since=min(
                (
                    value
                    for value in [
                        self.recovery_started
                        if self.recovering
                        else next(iter(self.receipt_times.values()), (None, None))[0],
                        *(page.created for page in self.pages.values()),
                    ]
                    if value is not None
                ),
                default=None,
            ),
        )

    def stage(self, request_id, payload, *, state="live", completed_at=None):
        serialized = canonical(payload)
        if stage_reply(self.db, request_id, serialized, state=state):
            self.receipt_times[request_id] = time.monotonic(), completed_at
            self.receipts += utf8_size(serialized) + RECEIPT_OVERHEAD
            self.metrics.count("durable_receipts")

    def add_page(self, job, page):
        if (
            sum(utf8_size(payload) + 160 for _, payload, _ in page.entries)
            > 2 * PAGE_WIRE_BYTES
        ):
            raise ValueError(
                "Normalized Batch page exceeds the reserved response bytes"
            )
        self.pages[job["id"]] = PendingPage(
            job,
            page,
            time.monotonic(),
            SpooledTemporaryFile(max_size=MIB, dir=self.path),
        )

    @property
    def pending(self):
        return bool(self.receipts or self.pages or self.flights)

    def _candidates(self, page):
        if page is not None:
            group = page.page.entries[page.offset : page.offset + GROUP_ROWS]
            ids = [rid for rid, _, _ in group]
            placeholders = ",".join("?" for _ in ids)
            sizes = dict(
                self.db.execute(
                    "SELECT id,length(CAST(row AS BLOB)) FROM requests "
                    f"WHERE id IN ({placeholders})",
                    ids,
                )
            )
            return [
                (
                    rid,
                    sizes[rid] if payload is not None else 0,
                    utf8_size(payload),
                    payload,
                    error,
                )
                for rid, payload, error in group
            ]
        busy = {
            entry.request_id
            for flight in self.flights.values()
            if flight.page is None
            for entry in flight.entries
        }
        if self.recovering:
            rows = self.db.execute(
                "SELECT id,length(CAST(row AS BLOB)),length(CAST(payload AS BLOB)) "
                "FROM requests WHERE state='received' ORDER BY rowid LIMIT ?",
                (GROUP_ROWS + len(busy),),
            )
            return [
                (rid, row_bytes, payload_bytes, None, None)
                for rid, row_bytes, payload_bytes in rows
                if rid not in busy
            ][:GROUP_ROWS]
        ready = (rid for rid in self.receipt_times if rid not in busy)
        ids = list(islice(ready, GROUP_ROWS))
        if not ids:
            return []
        placeholders = ",".join("?" for _ in ids)
        lengths = {
            rid: (row_bytes, payload_bytes)
            for rid, row_bytes, payload_bytes in self.db.execute(
                "SELECT id,length(CAST(row AS BLOB)),length(CAST(payload AS BLOB)) "
                f"FROM requests WHERE id IN ({placeholders})",
                ids,
            )
        }
        return [(rid, *lengths[rid], None, None) for rid in ids]

    def _group(self, page, available):
        candidates = self._candidates(page)
        contexts = member_contexts(
            self.db, [rid for rid, _, size, _, _ in candidates if size]
        )
        selected, size = [], 0
        for rid, row_bytes, payload_bytes, payload, error in candidates:
            context = contexts.get(rid, 0)
            added = 192 + row_bytes + payload_bytes + 4 * context
            if added > self.worker_limit:
                raise VerificationError(
                    "A verification row exceeds the worker byte budget"
                )
            if size + added > available or selected and size + added > GROUP_BYTES:
                break
            selected.append((rid, payload, error, context))
            size += added
        if not selected:
            return [], 0
        ids = [
            rid
            for rid, payload, _, _ in selected
            if page is None or payload is not None
        ]
        rows = {}
        if ids:
            placeholders = ",".join("?" for _ in ids)
            fields = "id,row,payload" if page is None else "id,row,NULL"
            rows = {
                rid: (raw, payload)
                for rid, raw, payload in self.db.execute(
                    f"SELECT {fields} FROM requests WHERE id IN ({placeholders})",
                    ids,
                )
            }
        return [
            Entry(
                rid,
                rows[rid][0] if rid in rows else "",
                rows[rid][1] if page is None else payload,
                error,
                context,
            )
            for rid, payload, error, context in selected
        ], size

    def fill(self):
        active = {flight.index for flight in self.flights.values()}
        busy_pages = {
            flight.page.job["id"] for flight in self.flights.values() if flight.page
        }
        available = self.worker_limit - sum(
            flight.bytes for flight in self.flights.values()
        )
        for index in range(self.count):
            if index in active or available <= 0:
                continue
            page = next(
                (p for job, p in self.pages.items() if job not in busy_pages), None
            )
            order = [page, None] if page and self.page_first else [None, page]
            self.page_first = not self.page_first
            for candidate in order if page else order[:1]:
                if candidate is None and not self.receipts:
                    continue
                group, size = self._group(candidate, available)
                if not group:
                    continue
                future = self.workers.submit(index, group)
                self.flights[future] = Flight(
                    index, group, candidate, time.monotonic(), size
                )
                future.add_done_callback(self.notify)
                available -= size
                if candidate is not None:
                    busy_pages.add(candidate.job["id"])
                break
        self.observe_bytes()

    def reap(self):
        groups = []
        for future, flight in self.flights.items():
            if future.done():
                groups.append((future, flight))
            elif time.monotonic() - flight.started > WORKER_TIMEOUT:
                raise VerificationError("Timed out verifying a campaign response group")
        for future, flight in groups:
            del self.flights[future]
            results, seconds = future.result()
            if len(results) != len(flight.entries):
                raise VerificationError("Verifier returned a mismatched result group")
            self.metrics.timing("verify", seconds)
            page = flight.page
            if page is None:
                committed = []
                with self.metrics.measure("result_commit"), self.db:
                    for entry, result in zip(flight.entries, results, strict=True):
                        if store_verified(
                            self.db, entry.request_id, None, result, "received"
                        ):
                            self.receipts -= utf8_size(entry.payload) + RECEIPT_OVERHEAD
                            received = self.receipt_times.pop(entry.request_id, None)
                            if received is None:
                                self.recovering -= 1
                                self.metrics.count("replayed_receipts")
                            else:
                                committed.append(received)
                finished = time.monotonic()
                for staged_at, completed_at in committed:
                    self.metrics.timing("receipt_to_commit", finished - staged_at)
                    if completed_at is not None:
                        self.metrics.timing(
                            "live_response_to_commit", finished - completed_at
                        )
                continue
            pickle.dump(results, page.spool, protocol=pickle.HIGHEST_PROTOCOL)
            page.offset += len(results)
            if page.offset == len(page.page.entries):
                with self.metrics.measure("result_commit"), self.db:
                    self._commit_page(page)
                del self.pages[page.job["id"]]
                page.spool.close()
                self.release(PAGE_CREDIT)
        self.observe_bytes()

    def _commit_page(self, pending):
        job, page, spool = pending.job, pending.page, pending.spool
        current = self.db.execute(
            "SELECT state,cursor,provider_id FROM batches WHERE id=?", (job["id"],)
        ).fetchone()
        if current is None or tuple(current) != (
            "poll",
            job["cursor"],
            job["provider_id"],
        ):
            raise VerificationError("Batch cursor changed before verification commit")
        spool.seek(0)
        entries = iter(page.entries)
        remaining = len(page.entries)
        while remaining:
            results = pickle.load(spool)
            for result in results:
                rid, payload, _ = next(entries)
                store_verified(self.db, rid, payload, result, "batch", batch=job["id"])
            remaining -= len(results)
        finish_page(self.db, job, page, None)

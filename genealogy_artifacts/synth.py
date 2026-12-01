"""Prepare, collect, verify, freeze and account for synthetic datasets."""

import argparse
import json
import os
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import ExitStack, closing
from queue import SimpleQueue

import requests

from . import campaign
from .agentic import cli as agentic
from .cli_args import positive
from .frozen import account, freeze, matched_family_quotas
from .prompts import manifest_metadata, read_manifest, write_manifest
from .recipe import read_recipe, require_approval, review
from .responses import (
    api_response,
    claim,
    clear_claim,
    import_responses,
    independent_response,
    response_store,
    save_response,
    validate_reasoning_parameters,
)
from .tokenization import load_recipe_tokenizer


def collect_live(config, rows, db, limit, workers):
    attempted = 0
    failure = None
    pending = {}
    sessions = SimpleQueue()
    workers = min(workers, limit)

    def send(route, row):
        session = sessions.get()
        try:
            return api_response(session, route, row)
        finally:
            sessions.put(session)

    def reap():
        nonlocal failure
        finished, _ = wait(pending, return_when=FIRST_COMPLETED)
        for future in finished:
            row = pending.pop(future)
            request_id = row["request_id"]
            try:
                payload = future.result()
                save_response(db, row, payload, expected_state="in_flight")
            except requests.HTTPError as error:
                status = getattr(error.response, "status_code", None)
                if status in {400, 401, 402, 403, 404, 422, 429}:
                    clear_claim(db, request_id)
                failure = failure or RuntimeError(
                    f"Request {request_id} returned HTTP {status}"
                )
            except Exception as error:
                failure = failure or RuntimeError(
                    f"Request {request_id} is in-flight and needs "
                    f"reconciliation ({type(error).__name__})"
                )

    with ExitStack() as resources:
        for _ in range(workers):
            sessions.put(resources.enter_context(requests.Session()))
        pool = resources.enter_context(ThreadPoolExecutor(max_workers=workers))
        for row in rows:
            if attempted == limit:
                break
            if len(pending) == workers:
                reap()
            if failure is not None:
                break
            route = config["teachers"][row["teacher"]]
            if not os.environ.get(route["api_key_env"]):
                failure = ValueError(
                    f"Missing API credential environment {route['api_key_env']}"
                )
                break
            try:
                validate_reasoning_parameters(route["parameters"])
            except ValueError as error:
                failure = error
                break
            if claim(db, row["request_id"]):
                pending[pool.submit(send, route, row)] = row
                attempted += 1
        while pending:
            reap()
    if failure is not None:
        raise failure
    return attempted


def collect(config, rows, args):
    attempted = 0
    with closing(response_store(args.store)) as db:
        if args.import_file:
            with open(args.import_file) as stream:
                import_responses(db, rows, stream, config)
        for row in rows:
            if row["teacher"] == "independent":
                save_response(db, row, independent_response(row, config))
        if args.live_requests:
            candidates = (row for row in rows if row["teacher"] != "independent")
            attempted = collect_live(
                config, candidates, db, args.live_requests, args.workers
            )
    return {"live_requests_attempted": attempted}


def parser():
    root = argparse.ArgumentParser(description=__doc__)
    root.add_argument("--recipes", default="configs/cohort-v1.yaml")
    commands = root.add_subparsers(dest="command", required=True)
    commands.add_parser("review")
    campaign.add_commands(commands.add_parser("campaign"))
    agentic.add_commands(commands.add_parser("agentic"))
    manifest = commands.add_parser("manifest")
    manifest.add_argument("--recipe", required=True)
    manifest.add_argument("--out", required=True)
    reporting = commands.add_parser("account")
    reporting.add_argument("datasets", nargs="+")
    reporting.add_argument("--scratch", default=":memory:")
    for name in ("collect", "freeze", "retry"):
        command = commands.add_parser(name)
        command.add_argument("--manifest", required=True)
        command.add_argument("--store", required=True)
        command.add_argument("--approved-recipe-sha256", required=True)
        if name == "collect":
            command.add_argument("--import-file")
            command.add_argument("--live-requests", type=positive)
            command.add_argument("--workers", type=positive, default=1)
        elif name == "freeze":
            command.add_argument("--out", required=True)
            command.add_argument("--tokenizer-cache", default="data/tokenizer")
            command.add_argument("--match-manifest", action="append", default=[])
            command.add_argument("--shard-rows", type=positive, default=4096)
        else:
            command.add_argument("--request-id", required=True)
    return root


def main():
    root = parser()
    args = root.parse_args()
    try:
        if args.command == "agentic":
            print(json.dumps(agentic.dispatch(args), indent=2))
            return
        if args.command == "campaign":
            print(json.dumps(campaign.dispatch(args), indent=2))
            return
        if args.command == "account":
            print(json.dumps(account(args.datasets, args.scratch), indent=2))
            return
        config, digest = read_recipe(args.recipes)
        if args.command == "review":
            print(review(config, digest), end="")
            return
        if args.command == "manifest":
            write_manifest(config, digest, args.recipe, args.out)
            return
        require_approval(digest, args.approved_recipe_sha256)
        metadata = manifest_metadata(args.manifest, digest)
        rows = list(read_manifest(config, args.manifest, metadata))
        if args.command == "collect":
            result = collect(config, rows, args)
        elif args.command == "retry":
            if not any(row["request_id"] == args.request_id for row in rows):
                raise ValueError("Request ID is absent from the manifest")
            with closing(response_store(args.store)) as db:
                clear_claim(db, args.request_id)
            result = {"retry_enabled_for": args.request_id}
        else:
            tokenizer, hashes = load_recipe_tokenizer(config, args.tokenizer_cache)
            name = metadata["recipe"]
            group = next(
                iter(
                    group
                    for group in config.get("shared_family_groups", [])
                    if name in group
                ),
                [name],
            )
            matched = {name: rows}
            for directory in args.match_manifest:
                companion = manifest_metadata(directory, digest)
                companion_name = companion["recipe"]
                if companion_name in matched:
                    raise ValueError(f"Duplicate matched manifest for {companion_name}")
                matched[companion_name] = list(
                    read_manifest(config, directory, companion)
                )
            if set(matched) != set(group):
                raise ValueError(f"Freeze requires the shared family group {group}")
            with closing(response_store(args.store)) as db:
                quotas = (
                    matched_family_quotas(
                        [matched[member] for member in group],
                        db,
                        tokenizer,
                        config["recipes"][name],
                    )
                    if len(group) > 1
                    else None
                )
                result = freeze(
                    config,
                    metadata,
                    rows,
                    db,
                    tokenizer,
                    hashes,
                    args.out,
                    args.shard_rows,
                    quotas,
                )
        print(json.dumps(result, indent=2))
    except (
        ValueError,
        RuntimeError,
        KeyError,
        OSError,
        requests.RequestException,
    ) as error:
        root.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()

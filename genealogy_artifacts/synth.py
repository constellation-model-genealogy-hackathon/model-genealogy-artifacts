"""Prepare, collect, verify, freeze and account for synthetic datasets."""

import argparse
import json
import os
from contextlib import closing

import requests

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
)
from .tokenization import load_recipe_tokenizer


def collect(config, rows, args):
    attempted = 0
    with closing(response_store(args.store)) as db, requests.Session() as session:
        if args.import_file:
            with open(args.import_file) as stream:
                import_responses(db, rows, stream, config)
        for row in rows:
            teacher = row["teacher"]
            if teacher == "independent":
                save_response(db, row, independent_response(row, config))
                continue
            if not args.live_requests or attempted == args.live_requests:
                continue
            route = config["teachers"][teacher]
            if not os.environ.get(route["api_key_env"]):
                raise ValueError(
                    f"Missing API credential environment {route['api_key_env']}"
                )
            if not claim(db, row["request_id"]):
                continue
            attempted += 1
            try:
                payload = api_response(session, route, row)
            except requests.HTTPError as error:
                if error.response.status_code in {400, 401, 402, 403, 404, 422, 429}:
                    clear_claim(db, row["request_id"])
                raise RuntimeError(
                    f"Request {row['request_id']} returned HTTP "
                    f"{error.response.status_code}"
                ) from None
            except Exception as error:
                raise RuntimeError(
                    f"Request {row['request_id']} is in-flight and needs "
                    f"reconciliation ({type(error).__name__})"
                ) from None
            save_response(db, row, payload, expected_state="in_flight")
    return {"live_requests_attempted": attempted}


def positive(value):
    integer = int(value)
    if integer < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return integer


def parser():
    root = argparse.ArgumentParser(description=__doc__)
    root.add_argument("--recipes", default="configs/cohort-v1.yaml")
    commands = root.add_subparsers(dest="command", required=True)
    commands.add_parser("review")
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
    except (ValueError, RuntimeError, KeyError, OSError) as error:
        root.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()

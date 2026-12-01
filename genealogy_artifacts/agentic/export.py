"""Project verified assistant targets into the existing frozen SFT input contract."""

from collections import Counter
from contextlib import closing
from copy import deepcopy
from datetime import date
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from jinja2 import TemplateError

from ..frozen import AGENTIC_APPROVAL_PREFIX, SCHEMA
from ..posttrain_cache import load_tokenizer, tokenizer_identity
from ..recipe import canonical, checksum, identity, new_directory, write_json
from ..responses import provider_reasoning
from ..tokenization import IGNORE
from .ledger import (
    TEACHERS,
    approved_roster,
    implementation_pin,
    message_and_actions,
    open_ledger,
    read_events,
    unsettled_requests,
)
from .sources import CURRICULA, strict_json, validate_tools

TOKENIZER_LOCKS = {
    "apertus-8b": "713ff33a68475d70e14860aedf56185101d0bb557542ec08bdd8ef5bda485490",
    "gemma-4-12b": "9d939725e291bd081b2a3d0f91644447259478211ec94750151809752837b348",
    "gemma-4-31b": "75535da343086157700c08d1224d1b810169b2c4984a3a345bf8cfb93c726274",
    "gpt-oss-20b": "0c67126848a765cf6e0ac58939a2e02a3377098067a1fb43f587cf3f62a0972a",
    "gpt-oss-120b": "0c67126848a765cf6e0ac58939a2e02a3377098067a1fb43f587cf3f62a0972a",
}


def trajectories(db, spec):
    for episode in db.execute(
        "SELECT * FROM episodes ORDER BY partition,source,family,teacher"
    ):
        key, teacher = episode["id"], episode["teacher"]
        history = read_events(db, key)
        if not history or history[-1][0] != "verdict" or not history[-1][1]["success"]:
            continue
        initial = history[0][1]
        tools = initial["tools"]
        schemas = validate_tools(tools)
        messages = list(initial["messages"])
        seen = {call["id"] for msg in messages for call in msg.get("tool_calls", [])}
        targets, receipts = [], []
        for kind, body, _ in history:
            if kind in {"receipt", "settlement"}:
                raw = body["raw"]
                receipts.append(raw["id"])
                message, actions = message_and_actions(
                    raw, teacher, schemas, seen, spec["max_tokens"]
                )
                seen.update(action["id"] for action in actions)
                targets.append(len(messages))
                messages.append(message)
            elif kind == "step":
                messages.extend(body["messages"])
        yield {
            "episode": key,
            "teacher": teacher,
            "source": episode["source"],
            "family": episode["family"],
            "task": strict_json(episode["task"])["id"],
            "partition": episode["partition"],
            "messages": messages,
            "tools": tools,
            "targets": targets,
            "receipt_ids": receipts,
            "event_sha256": history[-1][2],
            "verdict": history[-1][1],
        }


def native_messages(messages, student):
    normalized = deepcopy(messages)
    for msg in normalized:
        if msg["role"] != "assistant":
            continue
        reasoning = provider_reasoning(msg)
        content = msg.get("content") or ""
        if student == "apertus-8b":
            blocks = []
            if reasoning:
                blocks.append({"type": "thoughts", "text": reasoning})
            if content:
                blocks.append({"type": "response", "text": content})
            msg["content"] = {"blocks": blocks}
        else:
            msg["content"] = content
            msg["reasoning"] = reasoning
            msg["reasoning_content"] = reasoning
            for call in msg.get("tool_calls", []):
                args = call["function"]["arguments"]
                call["function"]["arguments"] = strict_json(args)
    return normalized


def harmony_template(template):
    # The shipped Jinja infers every response name from the last call and renders
    # only the first call. Keep its native framing and extend those two branches.
    first = "{%- set tool_call = message.tool_calls[0] %}"
    start = '{{- "<|start|>assistant to=" }}'
    end = "{%- set last_tool_call.name = tool_call.name %}"
    name = '" + last_tool_call.name'
    both = "{%- if message.content and message.thinking %}"
    analysis = "{%- elif message.thinking and not future_final_message.found %}"
    if not all(part in template for part in (first, start, end, name, both, analysis)):
        raise ValueError("Unrecognized GPT-OSS native tool template")
    # Preserve generated reasoning and accompanying user-visible commentary.
    old = template[template.index(both) : template.index(analysis) + len(analysis)]
    template = template.replace(
        old,
        "{%- if message.thinking and not future_final_message.found %}",
    )
    template = template.replace(
        start,
        "{%- if message.content %}"
        '{{- "<|start|>assistant<|channel|>commentary<|message|>" + '
        'message.content + "<|end|>" }}'
        "{%- endif %}" + start,
    )
    template = template.replace(
        start,
        "{%- for entry in message.tool_calls %}"
        "{%- set tool_call = entry.function or entry %}" + start,
    )
    template = template.replace(end, end + "{%- endfor %}")
    return template.replace(name, '" + (message.name or last_tool_call.name)')


def project(tokenizer, trajectory, target, student, context, template_date):
    raw = trajectory["messages"][: target + 1]
    messages = native_messages(raw, student)
    options = {"tools": trajectory["tools"], "enable_thinking": True, "tokenize": False}
    options["strftime_now"] = date.fromisoformat(template_date).strftime
    if student.startswith("gpt-oss"):
        options["builtin_tools"] = []
        options["chat_template"] = harmony_template(tokenizer.get_chat_template())
        for msg in messages:
            if msg["role"] != "assistant":
                continue
            if not msg.get("tool_calls"):
                msg.pop("tool_calls", None)
        if reason := provider_reasoning(raw[-1]):
            messages[-1]["thinking"] = reason
    prefix = tokenizer.apply_chat_template(
        messages[:-1], add_generation_prompt=True, **options
    )
    rendered = tokenizer.apply_chat_template(
        messages, add_generation_prompt=False, **options
    )
    # Some native generation prompts supply the opening thought channel.
    if not rendered.startswith(prefix) and prefix.endswith("<|channel>thought\n"):
        prefix = prefix.removesuffix("<|channel>thought\n")
    if not rendered.startswith(prefix) and student.startswith("gemma-4"):
        # This template closes an assistant's tool/commentary turn differently
        # when a subsequent assistant message is present.
        marker = "GENEALOGY_TARGET_BOUNDARY_" + identity(raw)
        probe = tokenizer.apply_chat_template(
            [*messages[:-1], {"role": "assistant", "content": marker}],
            add_generation_prompt=False,
            **options,
        )
        if probe.count(marker) != 1 or marker in rendered:
            raise ValueError("Cannot isolate the native Gemma target")
        prefix = probe.split(marker, 1)[0]
    if not rendered.startswith(prefix):
        raise ValueError("Native template changed the masked prefix")
    suffix = rendered[len(prefix) :]
    if student.startswith("gemma-4"):
        suffix = suffix.removesuffix("<|tool_response>")
        rendered = prefix + suffix
    reason = provider_reasoning(raw[-1])
    if reason and reason.strip() not in suffix:
        raise ValueError("Native template dropped teacher reasoning")
    for call in raw[-1].get("tool_calls", []):
        if call["function"]["name"] not in suffix:
            raise ValueError("Native template dropped teacher tool call")
    if (raw[-1].get("content") or "").strip() not in suffix:
        raise ValueError("Native template dropped teacher answer")

    encoded = tokenizer(rendered, add_special_tokens=False, return_offsets_mapping=True)
    tokens = encoded["input_ids"]
    if len(tokens) > context:
        return None, "over_context"
    if any(start < len(prefix) < end for start, end in encoded["offset_mapping"]):
        raise ValueError("Token crosses the supervision boundary")
    labels = [
        token if start >= len(prefix) and end > start else IGNORE
        for token, (start, end) in zip(tokens, encoded["offset_mapping"], strict=True)
    ]
    if not any(label != IGNORE for label in labels[1:]):
        raise ValueError("Native template produced no supervised tokens")
    return (tokens, labels), None


def freeze(ledger, out, views, context, *, curricula=False):
    if type(context) is not int or context <= 0:
        raise ValueError("Positive SFT context is required")
    with closing(open_ledger(ledger)) as db, new_directory(out) as staging:
        db.execute("BEGIN")
        (raw,) = db.execute("SELECT spec FROM config").fetchone()
        spec = strict_json(raw)
        digest = identity(spec)
        approved_roster(db, spec)
        if spec["mode"] == "canary":
            if implementation_pin() != spec["implementation_sha256"]:
                raise ValueError(
                    "The approved implementation differs from the installed code"
                )
            if any(unsettled_requests(db)):
                raise ValueError("Settle the canary requests before freezing")
        receipt = {
            "version": 1,
            "spec_sha256": digest,
            "mode": spec["mode"],
            "views": {},
        }
        trajectory_path = staging / "trajectories.jsonl"
        with trajectory_path.open("w") as stream:
            for trajectory in trajectories(db, spec):
                stream.write(canonical(trajectory) + "\n")
        receipt["trajectories_sha256"] = checksum(staging / "trajectories.jsonl")
        for student, path in views.items():
            if student not in TOKENIZER_LOCKS:
                raise ValueError(f"Unknown student {student}")
            path = Path(path)
            tokenizer = load_tokenizer(path)
            tokenizer_lock = tokenizer_identity(path, tokenizer)
            if identity(tokenizer_lock["files"]) != TOKENIZER_LOCKS[student]:
                raise ValueError(
                    f"Tokenizer snapshot differs from the lock for {student}"
                )
            for teacher in TEACHERS:
                name = f"{student}-{teacher}"
                receipt["views"][name] = write_view(
                    staging / name,
                    tokenizer,
                    student,
                    teacher,
                    context,
                    trajectory_path,
                    spec["template_date"],
                    {
                        "spec_sha256": digest,
                        "collection_mode": spec["mode"],
                        "trajectories_sha256": receipt["trajectories_sha256"],
                        "tokenizer": tokenizer_lock,
                    },
                )
            if curricula and student in CURRICULA:
                teacher, quotas = CURRICULA[student]
                name = f"{student}-curriculum"
                receipt["views"][name] = write_view(
                    staging / name,
                    tokenizer,
                    student,
                    teacher,
                    context,
                    trajectory_path,
                    spec["template_date"],
                    {
                        "spec_sha256": digest,
                        "collection_mode": spec["mode"],
                        "trajectories_sha256": receipt["trajectories_sha256"],
                        "tokenizer": tokenizer_lock,
                    },
                    quotas=quotas,
                )
        write_json(staging / "freeze.json", receipt)
    return receipt


def write_view(
    directory,
    tokenizer,
    student,
    selected_teacher,
    context,
    trajectory_path,
    template_date,
    collection,
    *,
    quotas=None,
):
    contract = {
        **collection,
        "student": student,
        "teacher": selected_teacher,
        "template_date": template_date,
        "context": context,
        "quotas": quotas,
        "label_policy_sha256": implementation_pin(),
        "split": "train",
    }
    directory.mkdir()
    buffers, counts, dispositions = [], Counter(), Counter()
    shards = []

    def flush():
        path = directory / f"part-{len(shards):06d}.parquet"
        pq.write_table(pa.Table.from_pylist(buffers, schema=SCHEMA), path)
        shards.append(
            {"file": path.name, "sha256": checksum(path), "rows": len(buffers)}
        )
        buffers.clear()

    rows, input_tokens = 0, 0
    with trajectory_path.open() as stream:
        for line in stream:
            trajectory = strict_json(line)
            teacher, source = trajectory["teacher"], trajectory["source"]
            pair = f"{teacher}/{source}"
            if teacher != selected_teacher or (
                quotas is not None and source not in quotas
            ):
                continue
            for ordinal, target in enumerate(trajectory["targets"]):
                try:
                    encoded, reason = project(
                        tokenizer, trajectory, target, student, context, template_date
                    )
                except (ValueError, TemplateError):
                    dispositions["template_boundary"] += 1
                    continue
                if encoded is None:
                    dispositions[reason] += 1
                    continue
                ids, labels = encoded
                count = len(labels) - labels.count(IGNORE)
                retained = count
                message = trajectory["messages"][target]
                if quotas is not None:
                    remaining = quotas[source] - counts[pair]
                    if remaining <= 0:
                        break
                    if count > remaining:
                        answer = (message.get("content") or "").strip()
                        if message.get("tool_calls") or not answer:
                            dispositions["quota_boundary"] += 1
                            continue
                        labeled = [
                            i for i, token in enumerate(labels) if token != IGNORE
                        ]
                        for i in labeled[: count - remaining]:
                            labels[i] = IGNORE
                        decoded = tokenizer.decode(
                            [token for token in labels if token != IGNORE],
                            skip_special_tokens=False,
                        )
                        if answer not in decoded:
                            dispositions["quota_boundary"] += 1
                            continue
                        retained = remaining
                counts[pair] += retained
                input_tokens += len(ids)
                rows += 1
                buffers.append(
                    {
                        "request_id": identity([trajectory["episode"], ordinal]),
                        "prompt_id": trajectory["task"],
                        "family_id": trajectory["family"],
                        "domain": trajectory["source"],
                        "teacher": trajectory["teacher"],
                        "prompt": canonical(trajectory["messages"][:target]),
                        "final_answer": trajectory["messages"][target].get("content"),
                        "visible_reasoning": provider_reasoning(
                            trajectory["messages"][target]
                        ),
                        "actual_teacher": TEACHERS[teacher][0],
                        "actual_provider": TEACHERS[teacher][2],
                        "generation_json": canonical(
                            {
                                "episode": trajectory["episode"],
                                "receipt_id": trajectory["receipt_ids"][ordinal],
                                "event_sha256": trajectory["event_sha256"],
                            }
                        ),
                        "input_ids": ids,
                        "labels": labels,
                        "assistant_tokens": count,
                        "supervised_tokens": retained,
                    }
                )
                if len(buffers) == 256:
                    flush()
    if buffers:
        flush()
    report = {
        "recipe": directory.name,
        "recipe_sha256": AGENTIC_APPROVAL_PREFIX
        + identity({"view": contract, "shards": shards}),
        "view_contract": contract,
        "split": "train",
        "tokenizer": collection["tokenizer"]["files"],
        "shards": shards,
        "input_tokens": input_tokens,
        "supervised_tokens": sum(counts.values()),
        "num_samples": rows,
        "tokens_by_pair": dict(counts),
        "excluded_targets": dict(dispositions),
    }
    if quotas is not None:
        report["quota_shortfalls"] = {
            source: quota - counts[f"{selected_teacher}/{source}"]
            for source, quota in quotas.items()
            if quota != counts[f"{selected_teacher}/{source}"]
        }
    write_json(directory / "dataset.json", report)
    return report

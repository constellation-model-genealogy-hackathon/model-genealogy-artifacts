"""Source inventory and conservative logged-turn verification."""

import ast
import json
import re
from copy import deepcopy
from hashlib import file_digest
from itertools import islice
from math import isfinite
from pathlib import Path

import pyarrow.parquet as pq
from jsonschema import SchemaError, validators
from referencing import Registry

from ..recipe import canonical, checksum, identity

# Data releases and planning allocations. Runner qualification is separate.
SOURCES = {
    "xlam": ("26d14ebfe18b1f7b524bd39b404b50af5dc97866", 6_000_000),
    "alfworld": (
        "5df77ea759f2211a4106082839ddbbb790f1ba4e7d097ed732cf453f72aa36cf",
        3_908_300,
    ),
    "toolsandbox": ("c8571d7854316d2e1c5f288e59fe1e34e53f6dd1", 600_000),
    "areal-sft": ("86971dc03da6e7c1a7933295e05b84aab8215386", 4_157_844),
    "scienceworld": ("e8216d6044e8e39be9fcb185e3b2dfb602584b52", 4_000_000),
    "tau2": ("c06b07dd7c4d4ec61ba6ff9bcdf0b15dd7ef36d4", 267_000),
    "areal-rl": ("86971dc03da6e7c1a7933295e05b84aab8215386", 2_973_000),
    "appworld": (None, 153_000),
    "swe-smith": ("ea6d7173829c7ec8fa16c22055699ff2e9188091", 38_000_000),
    "swe-gym": ("bb94ed9e39bbeb96a7fcbfb533b80f25a7fd59cb", 9_264_400),
    "r2e-gym": ("903d405799ac435061c41e72260c81ca5100f964", 30_783_800),
    "knowledge-agent": ("18b60c5a9925a85b6c45a6b6ca53e57a18701a51", 67_500_000),
    "dolci": ("dc042846f0f2de0f15eedae3d6ced04223ed47eb", 33_000_000),
    "leandojo": (
        "c324cfe9dd877a8a744bac09c37999be2fb1dcc38e6cc8c0f186fa05899a4c87",
        49_392_656,
    ),
}
CURRICULA = {
    "gpt-oss-20b": (
        "large",
        {"dolci": 33_000_000, "leandojo": 49_000_000, "swe-smith": 18_000_000},
    ),
    "gpt-oss-120b": (
        "inkling",
        {
            "knowledge-agent": 67_500_000,
            "xlam": 6_000_000,
            "scienceworld": 4_000_000,
            "r2e-gym": 22_500_000,
        },
    ),
}
DOLCI_TRAIN_SHARDS = (
    "e8fbb5b3708992117b858f5087aabb982f3dd58a853f6cb50da645017e23555b",
    "0048ae379195dfc090951df8e72699b115f5a3be7dccf37f83b7662ae63f40d9",
    "5fa9c7006f01bccd94274852966a1a860bec25c06e780fe38f8851ae99e98cdf",
    "99eb293f7e9d28b3cc7e5a70cd147d95230aae4e6919dabaf747c1dc8e813934",
    "6e1cec7cd1191d2471ed7fc7e2e01e201b832011aa36e7b84a994d6c396a1559",
    "fe1617d264aea898d5059a693c0c8533411d229349be69f6bb045e02c28369ca",
)
LOGGED = {"dolci", "xlam", "areal-sft", "knowledge-agent"}
TOOL_NAME = re.compile(r"[a-zA-Z0-9_-]{1,64}\Z")


def unique_object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate key in action JSON")
    return result


def reject_constant(value):
    raise ValueError(f"Invalid JSON number {value}")


def finite_float(value):
    number = float(value)
    if not isfinite(number):
        reject_constant(value)
    return number


def strict_json(value):
    return json.loads(
        value,
        object_pairs_hook=unique_object,
        parse_constant=reject_constant,
        parse_float=finite_float,
    )


def validate_tools(tools):
    schemas = {}
    for tool in tools:
        function = tool["function"]
        name = function["name"]
        if (
            tool["type"] != "function"
            or not TOOL_NAME.fullmatch(name)
            or name in schemas
        ):
            raise ValueError("Invalid or duplicate tool declaration")
        schema = function["parameters"]
        validator = validators.validator_for(schema)
        try:
            validator.check_schema(schema)
        except SchemaError as error:
            raise ValueError(f"Invalid schema for {name}") from error
        # JSON Schema accepts mathematically integral floats as integers.
        # Tool contracts preserve the source argument types.
        checker = validator.TYPE_CHECKER.redefine(
            "integer", lambda _, val: type(val) is int
        )
        schemas[name] = validators.extend(validator, type_checker=checker)(
            schema, registry=Registry()
        )
    return schemas


def validate_calls(calls, schemas, seen):
    if not isinstance(calls, list) or len(calls) > 64:
        raise ValueError("Expected an array of at most 64 tool calls")
    actions = []
    ids = set(seen)
    for call in calls:
        if not isinstance(call, dict) or call.get("type") != "function":
            raise ValueError("Expected a function call")
        call_id = call.get("id")
        if (
            not isinstance(call_id, str)
            or not 0 < len(call_id) <= 256
            or call_id in ids
        ):
            raise ValueError("Missing or duplicate tool call ID")
        function = call.get("function")
        if not isinstance(function, dict) or function.get("name") not in schemas:
            raise ValueError("Unknown tool")
        name = function["name"]
        raw = function.get("arguments")
        if not isinstance(raw, str):
            raise ValueError("Expected JSON-encoded tool arguments")
        arguments = strict_json(raw)
        if not isinstance(arguments, dict) or not schemas[name].is_valid(arguments):
            raise ValueError("Tool arguments failed schema validation")
        ids.add(call_id)
        actions.append({"id": call_id, "name": name, "arguments": arguments})
    return actions


def reference_action(action):
    return {"name": action["name"], "arguments": action["arguments"]}


def match_reference(actions, expected, *, unordered=False):
    def action_keys(items):
        # Integers and booleans are deliberately distinct, including in nested calls.
        return [canonical(reference_action(action)) for action in items]

    actual, target = action_keys(actions), action_keys(expected)
    return sorted(actual) == sorted(target) if unordered else actual == target


def tool_call(name, arguments, call_id):
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": canonical(arguments)},
    }


def dolci_calls(raw):
    """Decode published Python-shaped calls without executing source text."""
    statements = ast.parse(raw.strip(), mode="exec").body
    if any(not isinstance(statement, ast.Expr) for statement in statements):
        raise ValueError("Expected only Dolci calls")
    calls = [statement.value for statement in statements]
    if len(calls) == 1 and isinstance(calls[0], (ast.List, ast.Tuple)):
        calls = calls[0].elts
    parsed = []
    for call in calls:
        if not isinstance(call, ast.Call):
            raise ValueError("Unsupported Dolci call")
        arguments = {kw.arg: dolci_literal(kw.value) for kw in call.keywords}
        if call.args or None in arguments or len(arguments) != len(call.keywords):
            raise ValueError("Unsupported Dolci arguments")
        parsed.append((ast.unparse(call.func), arguments))
    return parsed


def dolci_target(row, ordinal=None):
    messages = []
    tools = []
    names = {}
    pending = []
    for index, source in enumerate(row["messages"]):
        if source.get("functions"):
            tools, names = adapt_tool_names(strict_json(source["functions"]))
        role, content = source["role"], source["content"]
        if role == "assistant" and source.get("function_calls"):
            parsed = dolci_calls(source["function_calls"])
            calls = [
                tool_call(names[name], args, f"logged-{index}-{i}")
                for i, (name, args) in enumerate(parsed)
            ]
            actions = validate_calls(calls, validate_tools(tools), ())
            if ordinal is None or index == ordinal:
                return {
                    "messages": messages,
                    "tools": tools,
                    "name_map": names,
                }, {"calls": [reference_action(action) for action in actions]}
            pending = calls
            messages.append({"role": role, "content": content, "tool_calls": calls})
        elif role == "environment":
            results = strict_json(content)["results"]
            if not pending or len(results) != len(pending):
                raise ValueError("Unlinked Dolci observations")
            messages.extend(
                {
                    "role": "tool",
                    "tool_call_id": call["id"],
                    "name": call["function"]["name"],
                    "content": canonical(result),
                }
                for call, result in zip(pending, results, strict=True)
            )
            pending = []
        else:
            if pending or role not in {"system", "user", "assistant"}:
                raise ValueError("Invalid Dolci message order")
            if role == "system" and source.get("functions"):
                # Translate the XML calling instructions to the declared tool protocol.
                content = (
                    "You are a helpful function-calling assistant. Use the supplied "
                    "tools when appropriate. Do not assume argument values."
                )
            messages.append({"role": role, "content": content})
    raise ValueError("No eligible Dolci target")


def xlam_target(row):
    tools = []
    for entry in strict_json(row["tools"]):
        properties = {}
        required = []
        for name, spec in entry["parameters"].items():
            properties[name] = {
                key: value for key, value in spec.items() if key != "required"
            }
            aliases = {
                "int": "integer",
                "float": "number",
                "str": "string",
                "bool": "boolean",
                "list": "array",
                "dict": "object",
            }
            raw_type = spec["type"]
            properties[name]["type"] = aliases.get(raw_type, raw_type)
            if spec.get("required", True) is True:
                required.append(name)
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": entry["name"],
                    "description": entry["description"],
                    "parameters": {
                        "type": "object",
                        "properties": properties,
                        "required": required,
                        "additionalProperties": False,
                    },
                },
            }
        )
    tools, names = adapt_tool_names(tools)
    schemas = validate_tools(tools)
    calls = [
        tool_call(names[entry["name"]], entry["arguments"], f"reference-{i}")
        for i, entry in enumerate(strict_json(row["answers"]))
    ]
    actions = validate_calls(calls, schemas, ())
    if not actions:
        raise ValueError("No eligible xLAM call")
    return {
        "messages": [{"role": "user", "content": row["query"]}],
        "tools": tools,
        "name_map": names,
    }, {
        "calls": [reference_action(action) for action in actions],
        "unordered": True,
    }


def normalized_prompt(messages):
    return identity(
        [
            " ".join(message["content"].casefold().split())
            for message in messages
            if message["role"] == "user"
        ]
    )


def dolci_literal(node):
    for child in ast.walk(node):
        if isinstance(child, ast.Name) and child.id in {"true", "false", "null"}:
            child.__class__ = ast.Constant
            child.value = {"true": True, "false": False, "null": None}[child.id]
    return ast.literal_eval(node)


def adapt_tool_names(upstream):
    tools = deepcopy(upstream)
    names = {}
    normalized_names = set()
    for item in tools:
        function = item["function"]
        name = function["name"]
        if name in names:
            raise ValueError("Duplicate upstream tool name")
        alias = name
        if not TOOL_NAME.fullmatch(name):
            alias = (
                re.sub(r"[^a-zA-Z0-9_-]", "_", name)[:50] + "_" + identity(name)[:12]
            )
        if alias in normalized_names:
            raise ValueError("Ambiguous normalized tool name")
        names[name] = alias
        normalized_names.add(alias)
        function["name"] = alias
    validate_tools(tools)
    return tools, names


def normalized_logged_messages(messages, tools, names):
    """Normalize AReaL or Knowledge Agent messages and their logged call linkage."""
    schemas = validate_tools(tools)
    normalized, pending, seen = [], {}, set()
    for i, original in enumerate(messages):
        message = {
            key: original[key]
            for key in (
                "role",
                "content",
                "reasoning",
                "reasoning_content",
            )
            if key in original
        }
        role = message["role"]
        if role != "tool" and pending:
            raise ValueError("Logged actions are missing tool results")
        if role == "assistant":
            calls = []
            for j, item in enumerate(original.get("tool_calls") or []):
                function = item.get("function", item)
                arguments = function["arguments"]
                if isinstance(arguments, str):
                    arguments = strict_json(arguments)
                calls.append(
                    tool_call(
                        names[function["name"]],
                        arguments,
                        item.get("id", f"logged-{i}-{j}"),
                    )
                )
            if calls:
                actions = validate_calls(calls, schemas, seen)
                pending = {action["id"]: action["name"] for action in actions}
                seen.update(pending)
                message["tool_calls"] = calls
        elif role == "tool":
            call_id = original.get("tool_call_id")
            if call_id is None:
                candidates = [
                    key
                    for key, name in pending.items()
                    if name == names.get(original.get("name"))
                ]
                if len(candidates) != 1:
                    raise ValueError("Ambiguous historical tool observation")
                (call_id,) = candidates
            message["tool_call_id"] = call_id
            message["name"] = pending.pop(call_id)
        elif role not in {"user", "system"}:
            raise ValueError("Unrecognized logged role")
        normalized.append(message)
    return normalized, pending


def logged_target(prefix, target, tools, *, unordered=False):
    tools, names = adapt_tool_names(tools)
    if target["role"] != "assistant" or not target.get("tool_calls"):
        raise ValueError("Text target lacks a concrete source verifier")
    messages, actions = normalized_logged_messages([*prefix, target], tools, names)
    if not actions:
        raise ValueError("Logged reference has no tool actions")
    calls = validate_calls(messages[-1]["tool_calls"], validate_tools(tools), ())
    return {"messages": messages[:-1], "tools": tools, "name_map": names}, {
        "calls": [reference_action(action) for action in calls],
        "unordered": unordered,
    }


def areal_target(row, domain_tools):
    # The release supplies policy and calls but uses the domain's native tool schemas.
    return logged_target(row["messages"], row["answer"], domain_tools)


def knowledge_targets(row):
    """Yield at most three admissible prefixes from a Knowledge Agent conversation."""
    emitted = 0
    for index, message in enumerate(row["messages"]):
        if not message.get("tool_calls") or message["role"] != "assistant":
            continue
        try:
            start, reference = logged_target(
                row["messages"][:index],
                message,
                row["tools"],
                unordered=row.get("parallel_tool_calls") is True,
            )
        except (KeyError, TypeError, ValueError):
            continue
        yield index, start, reference
        emitted += 1
        if emitted == 3:
            return


def areal_database(row, data_root, expected_sha256):
    """Resolve the release's declared snapshot without a default-database fallback."""
    relative = Path(row["db_path"])
    if (
        relative.is_absolute()
        or ".." in relative.parts
        or len(relative.parts) != 2
        or relative.parts[0] != "tau2_rl_database"
    ):
        raise ValueError("AReaL row does not declare a valid database artifact")
    root = Path(data_root).resolve()
    snapshot = (root / relative).resolve()
    if not snapshot.is_relative_to(root) or not snapshot.is_file():
        raise ValueError(f"Missing exact AReaL snapshot {relative}")
    if checksum(snapshot) != expected_sha256:
        raise ValueError(f"AReaL database checksum differs for {relative}")
    return snapshot


def canary_provenance(task, reference):
    source, start = task["source"], task["start"]
    if source == "scienceworld":
        upstream = f"scienceworld:{start['task']}:{start['variation']}"
        family = upstream
    elif source == "dolci":
        record = task["source_record"]
        shard, row, ordinal = (record[k] for k in ("shard", "row", "ordinal"))
        if any(type(i) is not int or i < 0 for i in (shard, row, ordinal)):
            raise ValueError("Invalid Dolci shard, row or target ordinal")
        if shard >= len(DOLCI_TRAIN_SHARDS):
            raise ValueError("Dolci shard is outside the pinned train release")
        with Path(record["path"]).open("rb") as handle:
            if file_digest(handle, "sha256").hexdigest() != DOLCI_TRAIN_SHARDS[shard]:
                raise ValueError("Dolci train shard differs from the release lock")
            handle.seek(0)
            parquet = pq.ParquetFile(handle)
            rows = (
                item
                for batch in parquet.iter_batches(columns=["messages"])
                for item in batch.to_pylist()
            )
            example = next(islice(rows, row, None), None)
        if example is None or identity(dolci_target(example, ordinal)) != identity(
            (start, reference)
        ):
            raise ValueError(
                "Dolci prefix or reference differs from the pinned train row"
            )
        upstream = f"dolci:{shard}:{row}"
        family = f"dolci:{identity(example['messages'])}"
    else:
        raise ValueError(f"No authenticated canary source adapter for {source}")
    if task["upstream_id"] != upstream or task["family"] != family:
        raise ValueError(
            "Canary task does not use its canonical upstream and family IDs"
        )

"""Decode one EnvScaler action from an Apertus assistant turn."""

import json
import re

from .serving import TOOLS_END, parse_tool_calls


def _unique_fields(pairs):
    fields = {}
    for key, value in pairs:
        if key in fields:
            raise ValueError("Duplicate action field")
        fields[key] = value
    return fields


def _action_object(value):
    if not isinstance(value, dict) or not isinstance(value.get("name"), str):
        raise ValueError("Expected a tool name")
    if not value["name"].strip() or not isinstance(value.get("arguments"), dict):
        raise ValueError("Expected a named tool and argument object")
    return value


class ApertusAction:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        convert = tokenizer.convert_tokens_to_ids
        self.open = convert("<|tools_prefix|>")
        self.close = convert(TOOLS_END)
        self.think = convert("<|inner_prefix|>")
        self.thought_end = convert("<|inner_suffix|>")
        self.special = {
            self.open,
            self.close,
            self.think,
            self.thought_end,
            *tokenizer.all_special_ids,
        }

    def __call__(self, ids, stops):
        if self.open in ids or self.close in ids:
            if (
                ids.count(self.open) != 1
                or ids.count(self.close) != 1
                or ids[-1] != self.close
            ):
                raise ValueError("Expected one complete native tool block")
            # The released template can open its tool field directly after thinking.
            # Only real delimiter IDs define the field. Decode the body losslessly.
            start = ids.index(self.open)
            body = ids[start + 1 : -1]
            if not body or any(token in self.special for token in body):
                raise ValueError("Invalid control token inside native tool block")
            text = self.tokenizer.decode(body, skip_special_tokens=False)
            calls = json.loads(text, object_pairs_hook=_unique_fields)
            if not isinstance(calls, list) or len(calls) != 1:
                raise ValueError("Expected exactly one native call")
            native = parse_tool_calls(text, {})
            if native:
                return _action_object(native[0]["function"])
            entry = calls[0]
            if isinstance(entry, dict):
                fields = set(entry)
                if fields == {"name", "arguments"} or (
                    fields == {"type", "name", "arguments"}
                    and entry["type"] == "function"
                ):
                    return _action_object(
                        {"name": entry["name"], "arguments": entry["arguments"]}
                    )
            raise ValueError("Unrecognized native call")

        visible = ids[:-1] if ids and ids[-1] in stops else ids
        if visible and visible[0] == self.think:
            if self.thought_end not in visible:
                raise ValueError("Unclosed thought")
            visible = visible[visible.index(self.thought_end) + 1 :]
        if not visible or any(token in self.special for token in visible):
            raise ValueError("Expected a visible JSON action")
        text = self.tokenizer.decode(visible, skip_special_tokens=False).strip()
        fence = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL | re.I)
        return _action_object(json.loads(fence[1] if fence else text))

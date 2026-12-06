import json
import re

import pytest

from genealogy_artifacts.apertus_rl_action import ApertusAction


class TurnTokenizer:
    markers = {
        "<|inner_prefix|>": 32,
        "<|inner_suffix|>": 33,
        "<|tools_prefix|>": 71,
        "<|tools_suffix|>": 72,
    }
    all_special_ids = [2, 68, *markers.values()]

    def convert_tokens_to_ids(self, token):
        return self.markers[token]

    def encode(self, text):
        ids = []
        for part in re.split("(" + "|".join(map(re.escape, self.markers)) + ")", text):
            if part in self.markers:
                ids.append(self.markers[part])
            else:
                ids.extend(ord(c) + 256 for c in part)
        return ids

    def decode(self, ids, *, skip_special_tokens):
        assert not skip_special_tokens
        return "".join(chr(token - 256) for token in ids)


OPEN = "<|tools_prefix|>"
CLOSE = "<|tools_suffix|>"
THINK = "<|inner_prefix|>"
END_THINK = "<|inner_suffix|>"
ACTION = {"name": "lookup", "arguments": {"id": "3"}}
NATIVE = '[{"lookup":{"id":"3"}}]'
WRAPPED = json.dumps([ACTION])


@pytest.mark.parametrize(
    "turn",
    [
        json.dumps(ACTION),
        "```json\n" + json.dumps(ACTION) + "\n```",
        THINK + "consider options" + END_THINK + json.dumps(ACTION),
        OPEN + NATIVE + CLOSE,
        THINK + "consider options" + OPEN + NATIVE + CLOSE,
        THINK + "consider options" + END_THINK + OPEN + WRAPPED + CLOSE,
        OPEN + json.dumps([{"type": "function", **ACTION}]) + CLOSE,
    ],
)
def test_single_apertus_action(turn):
    tok = TurnTokenizer()
    assert ApertusAction(tok)(tok.encode(turn), [2, 68, 72]) == ACTION


@pytest.mark.parametrize(
    "turn",
    [
        THINK + json.dumps(ACTION),
        THINK + json.dumps(ACTION) + END_THINK,
        THINK + OPEN + NATIVE + CLOSE + END_THINK,
        OPEN + NATIVE,
        NATIVE + CLOSE,
        OPEN + json.dumps([ACTION, ACTION]) + CLOSE,
        OPEN + NATIVE + CLOSE + OPEN + NATIVE + CLOSE,
        THINK + OPEN + NATIVE + OPEN + WRAPPED + CLOSE,
        OPEN + '[{"lookup":{},"lookup":{}}]' + CLOSE,
        OPEN + '[{"name":"lookup","arguments":"{}"}]' + CLOSE,
        OPEN + '[{"type":"message","name":"lookup","arguments":{}}]' + CLOSE,
    ],
)
def test_malformed_or_invisible_apertus_action(turn):
    tok = TurnTokenizer()
    with pytest.raises(ValueError):
        ApertusAction(tok)(tok.encode(turn), [2, 68, 72])

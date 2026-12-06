"""Apertus EnvScaler dialogue on the checkpoint's native chat template."""

import hashlib
import json
import os
from pathlib import Path

_COMPLETION = {
    "name": "chat_with_user",
    "description": (
        "Send a message to the user. When the task is complete, send Task Completed."
    ),
    "parameters": {
        "type": "object",
        "properties": {"content": {"type": "string"}},
        "required": ["content"],
    },
}


def prompt_tokens(tokenizer, initial):
    tools = list(initial["tools"])
    names = [tool.get("function", tool)["name"] for tool in tools]
    if "chat_with_user" not in names:
        tools.append({"type": "function", "function": _COMPLETION})
    messages = [
        {"role": "system", "content": initial["introduction"]},
        {"role": "user", "content": initial["task"]},
    ]
    return list(
        tokenizer.apply_chat_template(
            messages,
            tools=tools,
            enable_thinking=True,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=False,
        )
    )


def feedback_tokens(tokenizer, text, limit):
    content = tokenizer.encode(text, add_special_tokens=False)[:limit]
    # Treat literal role markers in a worker's text as data.
    safe_text = tokenizer.decode(content, skip_special_tokens=True)
    return [
        tokenizer.convert_tokens_to_ids("<|tool_output_start|>"),
        *tokenizer.encode(safe_text, add_special_tokens=False)[:limit],
        tokenizer.convert_tokens_to_ids("<|tool_output_end|>"),
    ]


def record_turn(trajectory, tokenizer, generated, continuation, action, result, turn):
    directory = os.environ.get("APERTUS_DIALOGUE_TRANSCRIPT_DIR")
    if not directory or turn > 3:
        return
    path = Path(directory) / ("turns-" + os.environ.get("RANK", "0") + ".jsonl")
    if path.exists() and path.stat().st_size >= 300_000:
        return
    start = len(trajectory.tokens) - len(continuation) - len(generated)
    sample_end = start + len(generated)
    row = {
        "session": hashlib.sha256(trajectory.session.encode()).hexdigest()[:24],
        "turn": turn,
        "name": action["name"] if action else None,
        "arguments": sorted(action["arguments"]) if action else [],
        "worker_invalid": result.get("invalid_action", False),
        "worker_done": result["done"],
        "context_tail": trajectory.tokens[max(0, start - 4) : start],
        "sample_tail": generated[-100:],
        "sample_tokens": len(generated),
        "all_sampled_trainable": all(trajectory.mask[start:sample_end]),
        "feedback_masked": not any(trajectory.mask[sample_end:]),
        "feedback_length": len(continuation),
        "feedback_prefix": continuation[:80],
        "feedback_last": continuation[-1:],
    }
    if turn <= 1:
        prompt = tokenizer.decode(trajectory.tokens[:start], skip_special_tokens=False)
        row["tools_enabled"] = "Tool Capabilities:\n" in prompt
        row["thinking_enabled"] = "Deliberation: enabled" in prompt
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row) + "\n")

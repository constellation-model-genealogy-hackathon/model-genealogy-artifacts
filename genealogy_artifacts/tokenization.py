"""Pinned Apertus tokenizer assets and exact assistant supervision boundaries."""

from pathlib import Path

import requests
from transformers import AutoTokenizer

from .recipe import checksum, new_directory

REPOSITORY = "https://raw.githubusercontent.com/swiss-ai/apertus-omni-tokenizer"
TOKENIZER_PATHS = {
    "tokenizer.json": "tokenizers/Apertus_1p5/tokenizer.json",
    "tokenizer_config.json": "tokenizers/Apertus_1p5/tokenizer_config.json",
    "special_tokens_map.json": "tokenizers/Apertus_1p5/special_tokens_map.json",
    "chat_template.jinja": "chat_templates/Apertus_1p5/chat_template.jinja",
}
IGNORE = -100


def load_tokenizer(revision, cache, expected_hashes=None):
    path = Path(cache) / revision
    if not path.exists():
        try:
            with new_directory(path) as staging:
                for name, remote in TOKENIZER_PATHS.items():
                    response = requests.get(
                        f"{REPOSITORY}/{revision}/{remote}", timeout=60
                    )
                    response.raise_for_status()
                    (staging / name).write_bytes(response.content)
        except FileExistsError:
            if not path.exists():
                raise
    hashes = {name: checksum(path / name) for name in TOKENIZER_PATHS}
    if expected_hashes is not None and hashes != expected_hashes:
        raise ValueError("Tokenizer cache differs from the pinned Swiss AI assets")
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    tokenizer.chat_template = (path / "chat_template.jinja").read_text()
    return tokenizer, hashes


def load_recipe_tokenizer(config, cache):
    student = config["student"]
    return load_tokenizer(
        student["tokenizer_revision"], cache, student.get("tokenizer_sha256")
    )


def conversation(prompt, final, reasoning):
    content = final
    if reasoning is not None:
        content = {
            "blocks": [
                {"type": "thoughts", "text": reasoning},
                {"type": "response", "text": final},
            ]
        }
    return [
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": content},
    ]


def encode_conversation(tokenizer, messages, final, reasoning=None):
    """Encode the candidate turn with its full conversation prefix."""
    if reasoning is not None:
        messages = [
            {
                **msg,
                "content": {"blocks": [{"type": "response", "text": msg["content"]}]},
            }
            if msg["role"] == "assistant"
            else msg
            for msg in messages
        ]
    prefix = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, return_dict=False
    )
    ids = tokenizer.apply_chat_template(
        [*messages, conversation("", final, reasoning)[-1]],
        tokenize=True,
        return_dict=False,
    )
    return assistant_suffix(prefix, ids)


def encode(tokenizer, prompt, final, reasoning=None):
    """The upstream template has no generation mask. Assert the token prefix."""
    return encode_conversation(
        tokenizer, [{"role": "user", "content": prompt}], final, reasoning
    )


def assistant_suffix(prefix, ids):
    if not prefix or ids[: len(prefix)] != prefix or len(ids) <= len(prefix):
        raise ValueError("Apertus template did not preserve the assistant prefix")
    labels = [IGNORE] * len(prefix) + ids[len(prefix) :]
    return ids, labels


def encode_many(tokenizer, entries):
    if not getattr(tokenizer, "is_fast", False):
        for entry in entries:
            try:
                yield encode(tokenizer, *entry)
            except ValueError:
                yield None
        return

    messages = [conversation(*entry) for entry in entries]
    prompts = tokenizer.apply_chat_template(
        [message[:1] for message in messages],
        tokenize=False,
        add_generation_prompt=True,
    )
    completed = tokenizer.apply_chat_template(messages, tokenize=False)
    encoded = tokenizer.backend_tokenizer.encode_batch(
        prompts + completed, add_special_tokens=False
    )
    for prefix, full in zip(
        encoded[: len(entries)], encoded[len(entries) :], strict=True
    ):
        try:
            yield assistant_suffix(prefix.ids, full.ids)
        except ValueError:
            yield None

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


def encode(tokenizer, prompt, final, reasoning=None):
    """The upstream template has no generation mask. Assert the token prefix."""
    messages = [{"role": "user", "content": prompt}]
    content = final
    if reasoning is not None:
        content = {
            "blocks": [
                {"type": "thoughts", "text": reasoning},
                {"type": "response", "text": final},
            ]
        }
    prefix = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, return_dict=False
    )
    ids = tokenizer.apply_chat_template(
        [*messages, {"role": "assistant", "content": content}],
        tokenize=True,
        return_dict=False,
    )
    if not prefix or ids[: len(prefix)] != prefix or len(ids) <= len(prefix):
        raise ValueError("Apertus template did not preserve the assistant prefix")
    labels = [IGNORE] * len(prefix) + ids[len(prefix) :]
    return ids, labels

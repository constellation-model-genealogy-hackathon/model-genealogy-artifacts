"""Obtain scoped reads for checkpoint objects using the transfer node's existing account."""

import requests
from huggingface_hub import HfApi

bucket = "henryac/runstore-a782c1d4"
api = HfApi()


def url(key):
    if not key.startswith("rl-native-dec05/gemma-31b-large-") or ".." in key.split("/"):
        raise ValueError("Unexpected private object path")
    with requests.get(
        "https://huggingface.co/buckets/" + bucket + "/resolve/" + key,
        headers=api._build_hf_headers(),
        allow_redirects=False,
        stream=True,
        timeout=30,
    ) as r:
        if r.is_redirect and r.headers["Location"].startswith("https://"):
            return r.headers["Location"]
        raise RuntimeError(
            "Private object resolution failed with status " + str(r.status_code)
        )


def bytes_at(key):
    if not key.endswith("_model_states.pt"):
        raise ValueError("Only the small saved model descriptors may be loaded whole")
    with requests.get(url(key), timeout=45, stream=True) as response:
        response.raise_for_status()
        if int(response.headers.get("Content-Length", 0)) > 4 << 20:
            raise ValueError("Oversized model descriptor")
        result = bytearray()
        for block in response.iter_content(1 << 16):
            result.extend(block)
            if len(result) > 4 << 20:
                raise ValueError("Oversized model descriptor")
        return bytes(result)

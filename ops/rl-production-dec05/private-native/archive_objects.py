"""Publish source-verified Xet objects from the guest and rehash independent reads."""
import json
from pathlib import Path
import re
import shlex
import sys

from huggingface_hub._buckets import _BucketAddFile
from huggingface_hub.utils._xet import (
    XetTokenType, _fetch_xet_connection_info_with_url, xet_connection_info_refresh_url,
)

HERE = Path(__file__).resolve().parent
WORK = HERE.parents[1] / "apertus-prod-dec04"
sys.path.insert(0, str(WORK))
import store


def archive_file(run, python, source, key, expected):
    if not re.fullmatch(r"[a-f0-9]{64}", expected["sha256"]) or expected["bytes"] <= 0:
        raise ValueError("Missing authenticated native shard identity")
    if (not key.startswith("rl-native-dec05/") or ".." in Path(key).parts
            or not Path(source).is_absolute() or not store.api.bucket_info(store.bucket).private):
        raise ValueError("Invalid private archive path or bucket visibility")
    command = shlex.join(["nice", "-n", "12", "ionice", "-c", "2", "-n", "7", python, "-c",
                          (HERE / "remote_object.py").read_text()])
    headers = store.api._build_hf_headers()

    def guest(operation, **args):
        data = dict(operation=operation, bytes=expected["bytes"], sha256=expected["sha256"], **args)
        result = run(command, input=json.dumps(data).encode(), capture_output=True, timeout=3600, check=False)
        if result.returncode:
            raise RuntimeError("Guest " + operation + " failed for " + Path(source).name)
        return json.loads(result.stdout)

    stored = list(store.api.get_bucket_paths_info(store.bucket, [key]))
    if not stored:
        url = xet_connection_info_refresh_url(token_type=XetTokenType.WRITE, repo_type="bucket",
                                              repo_id=store.bucket, endpoint=store.api.endpoint)
        info = _fetch_xet_connection_info_with_url(url, headers)
        uploaded = guest("upload", path=source, grant=dict(endpoint=info.endpoint,
                         token=info.access_token, expires=info.expiration_unix_epoch))
        op = _BucketAddFile(source=b"", destination=key, xet_hash=uploaded["xet_hash"],
                            size=uploaded["bytes"])
        store.api._batch_bucket_files(store.bucket, add=[op])
        stored = list(store.api.get_bucket_paths_info(store.bucket, [key]))
        if len(stored) != 1 or stored[0].xet_hash != uploaded["xet_hash"]:
            raise ValueError("Bucket content reference differs from guest upload")
    if len(stored) != 1 or (stored[0].path, stored[0].size) != (key, expected["bytes"]):
        raise ValueError("Private bucket contains a conflicting object")
    verified = guest("verify", url=store.url(key))
    return dict(path=key, xet_hash=stored[0].xet_hash, **verified)

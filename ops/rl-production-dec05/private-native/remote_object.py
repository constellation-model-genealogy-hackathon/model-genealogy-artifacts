"""Transfer one retained file using an expiring bucket grant sent over SSH stdin."""
import hashlib
import json
from pathlib import Path
import sys
import urllib.request


def execute(request):
    expected = request["sha256"], request["bytes"]
    if request["operation"] == "verify":
        with urllib.request.urlopen(request["url"], timeout=120) as stream:
            digest = hashlib.sha256()
            size = 0
            while block := stream.read(8 << 20):
                digest.update(block)
                size += len(block)
        if (digest.hexdigest(), size) != expected:
            raise ValueError("Private archive readback differs")
        return {"sha256": digest.hexdigest(), "bytes": size}

    if request["operation"] != "upload":
        raise ValueError("Unknown operation")
    import hf_xet
    path = Path(request["path"])
    if path.is_symlink() or not path.is_file() or path.stat().st_size != expected[1]:
        raise ValueError("Retained source differs from checkpoint manifest")
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected[0]:
            raise ValueError("Retained source hash mismatch")
    grant = request["grant"]
    with hf_xet.XetSession().new_upload_commit(endpoint=grant["endpoint"], token=grant["token"],
                                               token_expiry_unix_secs=grant["expires"]) as commit:
        handle = commit.start_upload_file(str(path))
    result = handle.result().xet_info
    if result.file_size != expected[1]:
        raise ValueError("Xet content size mismatch")
    return {"xet_hash": result.hash, "bytes": result.file_size}


if __name__ == "__main__":
    try:
        print(json.dumps(execute(json.load(sys.stdin))))
    except Exception as exc:
        # Never record signed URLs or grants in owner logs.
        print("Private archive transfer failed: " + type(exc).__name__, file=sys.stderr)
        sys.exit(1)

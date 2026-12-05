"""Exercise the pacing and independent restoration using four local TLS bodies."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import http.server
import os
from pathlib import Path
import signal
import ssl
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request

import pacer

BODY = b"native checkpoint stream fixture " * (1 << 18)
DIGEST = hashlib.sha256(BODY).hexdigest()


class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Length", str(len(BODY)))
        self.end_headers()
        for off in range(0, len(BODY), 32768):
            self.wfile.write(BODY[off : off + 32768])
            time.sleep(0.025)


def reader(root, url, cert):
    context = ssl.create_default_context(cafile=cert)

    def one(rank):
        digest = hashlib.sha256()
        total = 0
        with urllib.request.urlopen(
            url + "/" + str(rank), context=context, timeout=120
        ) as stream:
            while data := stream.read(128 * 1024):
                total += len(data)
                digest.update(data)
                if total == 128 * 1024:
                    (root / ("hash-started-" + str(rank))).touch()
        if total != len(BODY) or digest.hexdigest() != DIGEST:
            raise ValueError("Local streaming SHA changed")
        return digest.hexdigest()

    with ThreadPoolExecutor(4) as pool:
        pacer.write(root / "hashes.json", list(pool.map(one, range(4))))


def fixture_context(root):
    pacer.HERE = root
    row = pacer.read(root / "authority.json")

    def bind():
        if pacer.birth(row["pid"]) != row["birth"]:
            raise ValueError("Changed fixture identity")
        return row

    def count(_):
        flows = pacer.sockets({row["pid"]: "1b"})
        one = {str(i): v for (_, i), v in flows.items()}
        return {name: one for name in ("1b", "beam8", "beam16")}

    pacer.binding = bind
    pacer.counters = count


def check(root, url, cert, crash):
    root.mkdir()
    proc = subprocess.Popen(
        [sys.executable, __file__, "reader", str(root), url, str(cert)]
    )
    unit = f"gemma31-native-pace-fixture-{os.getpid()}-{int(crash)}"
    try:
        for _ in range(300):
            sockets = pacer.sockets({proc.pid: "1b"})
            pins = {str(i): v for (_, i), v in sockets.items() if v > 100000}
            if len(pins) == 4 and len(list(root.glob("hash-started-*"))) == 4:
                break
            time.sleep(0.02)
        assert len(pins) == 4
        row = dict(
            pid=proc.pid,
            birth=pacer.birth(proc.pid),
            invocation=unit,
            sockets={name: list(pins) for name in ("1b", "beam8", "beam16")},
        )
        pacer.write(root / "authority.json", row)
        (root / "window.json").touch()
        post = (
            "ExecStopPost=" + sys.executable + " " + __file__ + " resume " + str(root)
        )
        subprocess.run(
            [
                "systemd-run",
                "--user",
                "--quiet",
                "--collect",
                "--unit=" + unit,
                "--property=" + post,
                sys.executable,
                __file__,
                "control",
                str(root),
                "10" if crash else "1.25",
            ],
            check=True,
        )
        for _ in range(200):
            if (root / "held.json").exists():
                break
            time.sleep(0.02)
        assert (root / "held.json").is_file()
        if crash:
            subprocess.run(
                [
                    "systemctl",
                    "--user",
                    "kill",
                    "--kill-who=main",
                    "--signal=KILL",
                    unit,
                ],
                check=True,
            )
        for _ in range(220):
            if (root / "runnable.json").is_file():
                break
            time.sleep(0.02)
        assert (root / "runnable.json").is_file() and not (root / "held.json").exists()
        time.sleep(0.15)
        after = pacer.sockets({proc.pid: "1b"})
        assert all(after.get(("1b", i), 0) > v for i, v in pins.items())
        assert (
            proc.wait(timeout=12) == 0
            and pacer.read(root / "hashes.json") == [DIGEST] * 4
        )
        return dict(
            original_socket_inodes=4,
            full_sha_files=4,
            sha256=DIGEST,
            streamed_bytes=4 * len(BODY),
            partially_hashed_before_control=True,
            restoration="ExecStopPost after controller SIGKILL"
            if crash
            else "scheduled interval",
        )
    finally:
        if proc.poll() is None:
            proc.send_signal(signal.SIGCONT)
            proc.terminate()
            proc.wait()


def main():
    with tempfile.TemporaryDirectory(prefix="gemma31-readback-pace-") as t:
        path = Path(t)
        cert = path / "cert.pem"
        key = path / "key.pem"
        subprocess.run(
            [
                "openssl",
                "req",
                "-x509",
                "-newkey",
                "rsa:2048",
                "-nodes",
                "-keyout",
                str(key),
                "-out",
                str(cert),
                "-subj",
                "/CN=localhost",
                "-addext",
                "subjectAltName=IP:127.0.0.1",
                "-days",
                "1",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
        )
        with http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
            context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            context.load_cert_chain(cert, key)
            server.socket = context.wrap_socket(server.socket, server_side=True)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            url = "https://127.0.0.1:" + str(server.server_port)
            try:
                with ThreadPoolExecutor(2) as pool:
                    outputs = list(
                        pool.map(
                            lambda crash: check(path / str(crash), url, cert, crash),
                            (False, True),
                        )
                    )
            finally:
                server.shutdown()
    pacer.write(
        pacer.HERE / "qualification.json",
        dict(
            utc=pacer.now(),
            outcomes=outputs,
            pacer_sha256=hashlib.sha256(Path(pacer.__file__).read_bytes()).hexdigest(),
            cloud_requests=0,
        ),
    )
    print(
        "Eight live TLS/hash contexts completed, including independent process-death restoration.",
        flush=True,
    )


if __name__ == "__main__":
    os.umask(0o077)
    if len(sys.argv) == 1:
        main()
    elif sys.argv[1] == "reader":
        reader(Path(sys.argv[2]), sys.argv[3], sys.argv[4])
    else:
        fixture_context(Path(sys.argv[2]))
        if sys.argv[1] == "control":
            pacer.pace(float(sys.argv[3]), "trial")
        elif sys.argv[1] == "resume":
            pacer.restore(False)
        else:
            raise SystemExit("Unknown fixture operation")

"""A stand-in for uvicorn, for tests/test_local.py: ``run()`` serves HTTP the
way mbdr's server does where the lifecycle is concerned, without torch or a
model. Put this directory first on the server's PYTHONPATH.

It answers /health (503 until "loaded", then 200), /settings (the MBDR_*
environment it got, and run()'s arguments), and /slow (a request that takes
a while, to be in progress during a stop). On SIGTERM it stops accepting,
finishes requests in progress, and exits, as uvicorn does.

MBDR_TEST_STANDIN selects a misbehavior: "fail" exits while starting, as a
server with a bad model does; "ignore-term" ignores SIGTERM, as a hung one
would. MBDR_TEST_STANDIN_LOAD_SECONDS is how long "loading" takes.
"""

import json
import os
import signal
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def run(app, host, port, **options):
    mode = os.environ.get("MBDR_TEST_STANDIN", "ok")
    print(f"stand-in uvicorn: {app} on {host}:{port}", flush=True)
    if mode == "fail":
        print("RuntimeError: the model at /m is org/other, not this profile's")
        sys.exit(3)
    loaded_at = time.monotonic() + float(
        os.environ.get("MBDR_TEST_STANDIN_LOAD_SECONDS", "0")
    )

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/health":
                ready = time.monotonic() >= loaded_at
                self._reply(200 if ready else 503, {"status": "ok"})
            elif self.path == "/settings":
                environment = {
                    name: value
                    for name, value in os.environ.items()
                    if name.startswith(("MBDR_", "EMBED_", "HF_", "CUDA_"))
                }
                self._reply(
                    200,
                    {"app": app, "options": options, "environment": environment},
                )
            elif self.path == "/slow":
                time.sleep(1.5)
                self._reply(200, {"finished": True})
            else:
                self._reply(404, {})

        def _reply(self, status, body):
            data = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    class Server(ThreadingHTTPServer):
        daemon_threads = False  # server_close() waits for requests in progress
        block_on_close = True

    server = Server((host, port), Handler)

    def on_term(signum, frame):
        if mode != "ignore-term":
            threading.Thread(target=server.shutdown).start()

    signal.signal(signal.SIGTERM, on_term)
    server.serve_forever()
    server.server_close()

"""Serve the compiled RoadCheck demonstration on this computer only."""
import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import socket
from urllib.request import urlopen
import webbrowser


class LocalDemoServer(ThreadingHTTPServer):
    allow_reuse_address = False

    def server_bind(self):
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent / "dist"
    required = (root / "index.html", root / "models" / "metadata.json", root / "models" / "model.onnx")
    if not all(path.is_file() for path in required):
        raise SystemExit("Build and install the verified model before starting the demo.")
    handler = partial(SimpleHTTPRequestHandler, directory=str(root))
    url = f"http://127.0.0.1:{args.port}/"
    try:
        server = LocalDemoServer(("127.0.0.1", args.port), handler)
    except OSError:
        try:
            with urlopen(url + "models/metadata.json", timeout=2) as response:
                running = json.load(response)
            expected = json.loads(required[1].read_text())
            if running["model_sha256"] != expected["model_sha256"]:
                raise ValueError("Different model")
        except (OSError, ValueError, KeyError):
            raise SystemExit(f"Port {args.port} is already in use. Choose a different --port.")
        print(f"RoadCheck AI is already running at {url}.", flush=True)
        if not args.no_browser:
            webbrowser.open(url)
        return
    with server:
        print(f"RoadCheck AI is available at {url}. Press Ctrl+C to stop.", flush=True)
        if not args.no_browser:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Lokaler Webserver fuer schleumel-schwurbel.html MIT Cross-Origin-Isolation.

Warum: onnxruntime-web nutzt nur dann mehrere CPU-Threads (SharedArrayBuffer),
wenn das Dokument "cross-origin isolated" ist. Dafuer muessen diese Header
gesetzt sein:
    Cross-Origin-Opener-Policy:   same-origin
    Cross-Origin-Embedder-Policy: require-corp
Der eingebaute `python3 -m http.server` sendet sie nicht.

Aufruf:
    python3 serve.py            # Port 8000
    python3 serve.py 8080       # anderer Port

Dann oeffnen:  http://localhost:8000/schleumel-schwurbel.html
Im Protokoll der Seite muss "Threads" bzw. "WebGPU" stehen.
"""
import sys
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer


class Handler(SimpleHTTPRequestHandler):
    extensions_map = {
        **SimpleHTTPRequestHandler.extensions_map,
        ".js": "text/javascript",
        ".mjs": "text/javascript",
        ".json": "application/json",
        ".wasm": "application/wasm",
        ".onnx": "application/octet-stream",
    }

    def end_headers(self):
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        self.send_header("Cross-Origin-Resource-Policy", "cross-origin")
        self.send_header("Cache-Control", "no-store")
        super().end_headers()


def main():
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
    httpd = ThreadingHTTPServer(("", port), partial(Handler, directory="."))
    print(f"Server laeuft:  http://localhost:{port}/schleumel-schwurbel.html")
    print("COOP/COEP aktiv -> crossOriginIsolated=true -> WASM-Multithreading moeglich.")
    print("Beenden mit Strg+C.")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nGestoppt.")


if __name__ == "__main__":
    main()

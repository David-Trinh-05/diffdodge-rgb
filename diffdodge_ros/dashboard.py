"""Serve DiffDodge flight telemetry live or replay a trace at simulation speed."""

import argparse
from contextlib import suppress
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
import time
from urllib.parse import urlsplit

PAGE = b"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>DiffDodge Flight Dashboard</title>
<style>
body{font:16px system-ui;color:#e1e8eb;background:#131c21;margin:24px auto;max-width:900px;padding:0 16px}
main{display:grid;grid-template-columns:repeat(auto-fit,minmax(270px,1fr));gap:12px}
section{background:#1c2b32;padding:14px;border-radius:8px}h1{font-size:24px}h2{font-size:16px;margin:0 0 10px}
img,canvas{width:100%;aspect-ratio:4/3;background:#10181d;object-fit:contain}
canvas{image-rendering:pixelated}pre{line-height:1.8;white-space:pre-wrap;margin:0}
</style>
<h1>DiffDodge Flight Dashboard</h1><main>
<section><h2>RGB</h2><img id="rgb" alt="Latest RGB frame" hidden></section>
<section><h2>DA2 depth</h2><img id="depth" alt="Latest DA2 depth frame" hidden></section>
<section><h2>Policy grid</h2><canvas id="grid" width="16" height="12" aria-label="16 by 12 depth grid"></canvas></section>
<section><h2>Flight telemetry</h2><pre id="motion" aria-live="off">Waiting for trace</pre></section>
</main><script>
const ctx = document.querySelector('#grid').getContext('2d');
const motion = document.querySelector('#motion');
const events = new EventSource('/events');
const fmt = x => Number.isFinite(x) ? x.toFixed(2) : '-';
const vec = x => Array.isArray(x) ? x.map(fmt).join(', ') : '-';
events.onmessage = ({data}) => {
  const frame = JSON.parse(data);
  for (const name of ['rgb', 'depth']) {
    const img = document.getElementById(name), version = frame[name + '_version'];
    if (version && img.dataset.version !== version) {
      img.dataset.version = version; img.onload = () => img.hidden = false;
      img.onerror = () => { img.hidden = true; delete img.dataset.version; };
      img.src = '/' + name + '.png?v=' + version;
    } else if (!version) { img.hidden = true; delete img.dataset.version; }
  }
  const grid = Array.isArray(frame.grid) ? frame.grid.flat(Infinity) : [];
  if (grid.length === 192) grid.forEach((x, i) => {
    const intensity = Math.min(1, Math.max(0, (x + 0.45) / (x + 1.45)));
    ctx.fillStyle = Number.isFinite(x) ? 'hsl(190 85% ' + (14 + 65 * intensity) + '%)' : '#10181d';
    ctx.fillRect(i % 16, Math.floor(i / 16), 1, 1);
  });
  motion.textContent = 'Time  ' + fmt(frame.t_sim) + ' s   ' + (frame.mode || '') +
    '\\nAcceleration  [' + vec(frame.a_cmd) + '] m/s^2\\nEKF velocity  [' + vec(frame.v) + '] m/s' +
    '\\nEKF speed  ' + fmt(Array.isArray(frame.v) && frame.v.every(Number.isFinite) ? Math.hypot(...frame.v) : NaN) + ' m/s';
};
events.addEventListener('end', () => events.close());
</script>"""
IMAGES = ("rgb.png", "depth.png")


def _decode(raw):
    return json.loads(raw, parse_constant=lambda _: None)


def _latest(trace):
    with suppress(FileNotFoundError):
        with trace.open("rb") as stream:
            stream.seek(max(0, stream.seek(0, 2) - 65536))
            lines = stream.read().splitlines()
        for line in reversed(lines):
            with suppress(ValueError):
                row = _decode(line)
                if isinstance(row, dict) and "t_sim" in row:
                    return row
    return {}


class Dashboard(ThreadingHTTPServer):
    def __init__(self, address, trace, replay=False):
        self.trace, self.replay = trace, replay
        self.live = trace.parent / "live"
        self.stop = threading.Event()
        super().__init__(address, Handler)

    def server_close(self):
        self.stop.set()
        super().server_close()


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        path = urlsplit(self.path).path
        with suppress(BrokenPipeError, ConnectionResetError, TimeoutError):
            if path == "/events":
                self.connection.settimeout(5)
                self._headers("text/event-stream")
                self._stream()
            elif path == "/":
                self._respond(PAGE, "text/html; charset=utf-8")
            elif path[1:] in IMAGES and (image := self.server.live / path[1:]).is_file():
                try:
                    self._respond(image.read_bytes(), "image/png")
                except FileNotFoundError:
                    self.send_error(404)
            else:
                self.send_error(404)

    def _headers(self, content_type, length=None):
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "no-store")
        if length is not None:
            self.send_header("Content-Length", str(length))
        self.end_headers()

    def _respond(self, body, content_type):
        self._headers(content_type, len(body))
        self.wfile.write(body)

    def _send(self, row):
        for file in IMAGES:
            with suppress(FileNotFoundError):
                row[file[:-4] + "_version"] = str((self.server.live / file).stat().st_mtime_ns)
        self.wfile.write(f"data: {json.dumps(row, allow_nan=False)}\n\n".encode())

    def _stream(self):
        server = self.server
        if server.replay:
            start, first = time.monotonic(), None
            with server.trace.open(encoding="utf-8") as trace:
                for line in trace:
                    if not line.strip():
                        continue
                    row = _decode(line)
                    stamp = row["t_sim"]
                    first = stamp if first is None else first
                    if server.stop.wait(max(0, start + stamp - first - time.monotonic())):
                        return
                    self._send(row)
            self.wfile.write(b"event: end\ndata: {}\n\n")
            return
        while not server.stop.is_set():
            row = _latest(server.trace)
            with suppress(FileNotFoundError, ValueError):
                grid = _decode((server.live / "grid.json").read_bytes())
                row["grid"] = grid.get("grid") if isinstance(grid, dict) else grid
            self._send(row)
            server.stop.wait(0.1)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--run-dir", type=Path)
    source.add_argument("--replay", type=Path, metavar="TRACE_JSONL")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args(argv)
    if args.replay and not args.replay.is_file():
        parser.error(f"Trace does not exist: {args.replay}")
    trace = args.replay or args.run_dir / "trace.jsonl"
    with Dashboard(("127.0.0.1", args.port), trace, replay=args.replay is not None) as server:
        print(f"DiffDodge dashboard at http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()

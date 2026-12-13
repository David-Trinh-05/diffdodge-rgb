"""DiffDodge-RGB monitoring dashboard (stdlib only, served on 127.0.0.1).

Replay a finished SITL flight or follow a running evaluation batch in the browser:

    python -m diffdodge_ros.dashboard --replay RUNS/v10/devF/runs/dev_800300__rgb_ppo [--speed 2]
    python -m diffdodge_ros.dashboard --live RUNS/v10/devF            # follows the newest flight of a batch

Panels: top-down map (obstacles, trajectory, goal), side view (altitude band, 4 m ceiling), the 12x16 depth grid the
policy sees, speed / acceleration-command history, and flight status (mode, latency, outcome).
Reads only the files the node already writes: trace.jsonl, policy_io.jsonl, node_summary.json and results/*.json.
"""
import argparse
import glob
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

DATA = Path("/home/sup/data/diffdodge")
TRACE_HZ = 10.0


def find_world(world_id, extra=None):
    roots = [Path(extra)] if extra else []
    roots += sorted(DATA.glob("worlds*"))
    for root in roots:
        for path in (root / f"{world_id}.json", root / "dev" / f"{world_id}.json", root / "test3" / f"{world_id}.json"):
            if path.is_file():
                return json.loads(path.read_text())
    raise FileNotFoundError(f"world {world_id} not found under {[str(r) for r in roots]}")


def latest_attempt(run_dir):
    attempts = sorted(Path(run_dir).glob("attempt_*"), key=lambda p: int(p.name.split("_")[1]))
    return attempts[-1] if attempts else None


def outcome_of(run_dir):
    run_dir = Path(run_dir)
    res = run_dir.parent.parent / "results" / f"{run_dir.name}.json"
    if res.is_file():
        d = json.loads(res.read_text())
        return dict(outcome=d.get("outcome"), t_sim=d.get("t_sim"), min_clearance=d.get("min_clearance"))
    return None


class Follower:
    """Incrementally reads trace.jsonl / policy_io.jsonl of one flight and yields dashboard events."""

    def __init__(self, run_dir):
        self.run_dir = Path(run_dir)
        self.world_id, _, self.system = self.run_dir.name.partition("__")
        self.attempt = latest_attempt(self.run_dir)
        self.pos = {"trace.jsonl": 0, "policy_io.jsonl": 0}
        self.last_trace_t = -1e9
        self.buf = {"trace.jsonl": "", "policy_io.jsonl": ""}

    def _read_new(self, name):
        if self.attempt is None:
            self.attempt = latest_attempt(self.run_dir)
            if self.attempt is None:
                return []
        path = self.attempt / name
        if not path.is_file():
            return []
        with path.open() as f:
            f.seek(self.pos[name])
            chunk = f.read()
            self.pos[name] = f.tell()
        text = self.buf[name] + chunk
        lines = text.split("\n")
        self.buf[name] = lines.pop()   # keep a partial last line for the next read
        out = []
        for line in lines:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
        return out

    def poll(self):
        events = []
        for d in self._read_new("trace.jsonl"):
            t = d.get("t_sim")
            if t is None or t - self.last_trace_t < 1.0 / TRACE_HZ:
                continue
            self.last_trace_t = t
            events.append(("trace", dict(t=t, p=d.get("p_gt"), v=d.get("v"), a=d.get("a_cmd"), mode=d.get("mode"),
                                         img_age=d.get("img_age"), inf_age=d.get("inf_age"))))
        for d in self._read_new("policy_io.jsonl"):
            events.append(("policy", dict(t=d.get("stamp", d.get("t")), grid=d.get("grid"), a=d.get("a_raw"))))
        return events

    def summary(self):
        s = self.attempt / "node_summary.json" if self.attempt else None
        out = outcome_of(self.run_dir) or {}
        if s is not None and s.is_file():
            d = json.loads(s.read_text())
            out.update(lat_p95=d.get("lat_p95"), phase=d.get("phase_at_end"))
        return out


def replay_events(run_dir):
    """All events of a finished flight, sorted by sim time."""
    f = Follower(run_dir)
    ev = f.poll()
    ev.sort(key=lambda e: e[1]["t"] or 0.0)
    return ev, f.summary()


PAGE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>DiffDodge-RGB dashboard</title>
<style>
 :root { --bg:#0f1419; --panel:#182029; --ink:#e6edf3; --mute:#8b98a5; --line:#2a3542; --acc:#4cc2ff; --bad:#ff6b6b; --ok:#5ad17a; }
 body { margin:0; background:var(--bg); color:var(--ink); font:14px/1.4 system-ui, sans-serif; }
 header { display:flex; gap:24px; align-items:baseline; padding:12px 20px; border-bottom:1px solid var(--line); }
 header h1 { font-size:18px; margin:0; } header .sub { color:var(--mute); }
 main { display:grid; grid-template-columns: 2fr 1fr; gap:12px; padding:12px 20px; }
 .card { background:var(--panel); border:1px solid var(--line); border-radius:8px; padding:10px 12px; }
 .card h2 { font-size:13px; font-weight:600; color:var(--mute); margin:0 0 6px; text-transform:uppercase; letter-spacing:.04em; }
 canvas { width:100%; display:block; }
 .stats { display:grid; grid-template-columns: repeat(2, 1fr); gap:6px 12px; }
 .stat .k { color:var(--mute); font-size:12px; } .stat .v { font-size:20px; font-variant-numeric: tabular-nums; }
 .outcome { font-size:22px; font-weight:700; } .success { color:var(--ok); } .fail { color:var(--bad); }
</style></head><body>
<header><h1>DiffDodge-RGB</h1><span class="sub" id="title">connecting…</span></header>
<main>
 <div style="display:grid; gap:12px">
  <div class="card"><h2>Top-down map</h2><canvas id="map" width="1100" height="480"></canvas></div>
  <div class="card"><h2>Side view</h2><canvas id="side" width="1100" height="190"></canvas></div>
 </div>
 <div style="display:grid; gap:12px; align-content:start">
  <div class="card"><h2>Flight status</h2><div class="stats" id="stats"></div></div>
  <div class="card"><h2>Policy input: 12×16 nearest depth (m)</h2><canvas id="grid" width="480" height="360"></canvas></div>
  <div class="card"><h2>Speed (m/s) and |a_cmd| (m/s²)</h2><canvas id="hist" width="480" height="200"></canvas></div>
 </div>
</main>
<script>
const S = { world:null, trail:[], grid:null, hist:[], last:null, summary:null };
const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const MATS = ['#9aa5b1','#7f8c99','#6c7a89','#5c6b7a','#4e5d6c','#41505f','#354452','#2a3846'];

function mapXf(c){ const W=c.width,H=c.height,b=S.world.bounds; const sx=W/(b[1]-b[0]), sy=H/(b[3]-b[2]); const s=Math.min(sx,sy);
  return { s, x:x=> (x-b[0])*s, y:y=> H-(y-b[2])*s - (H-(b[3]-b[2])*s)/2 }; }

function drawMap(){
  const c=document.getElementById('map'), g=c.getContext('2d'); g.clearRect(0,0,c.width,c.height);
  if(!S.world) return; const T=mapXf(c);
  g.strokeStyle=css('--line'); g.lineWidth=1;
  for(let x=0;x<=32;x+=5){ g.beginPath(); g.moveTo(T.x(x),T.y(-6)); g.lineTo(T.x(x),T.y(6)); g.stroke(); }
  for(const o of S.world.obstacles){
    const h = o.type==='box' ? o.size[2] : (o.h||4); g.fillStyle = MATS[o.mat%8]; g.globalAlpha = 0.45+0.55*Math.min(h,4)/4;
    if(o.type==='cyl'){ g.beginPath(); g.arc(T.x(o.xy[0]),T.y(o.xy[1]),Math.max(2,o.r*T.s),0,7); g.fill(); }
    else if(o.type==='sph'){ g.beginPath(); g.arc(T.x(o.c[0]),T.y(o.c[1]),o.r*T.s,0,7); g.fill(); }
    else { g.save(); g.translate(T.x(o.c[0]),T.y(o.c[1])); g.rotate(-o.yaw); g.fillRect(-o.size[0]*T.s/2,-o.size[1]*T.s/2,o.size[0]*T.s,o.size[1]*T.s); g.restore(); }
  }
  g.globalAlpha=1; const goal=S.world.goal; g.setLineDash([6,5]); g.strokeStyle=css('--ok'); g.beginPath(); g.arc(T.x(goal[0]),T.y(goal[1]),1.0*T.s,0,7); g.stroke(); g.setLineDash([]);
  if(S.trail.length){ g.strokeStyle=css('--acc'); g.lineWidth=2.5; g.beginPath();
    S.trail.forEach((p,i)=> i? g.lineTo(T.x(p[0]),T.y(p[1])) : g.moveTo(T.x(p[0]),T.y(p[1]))); g.stroke();
    const p=S.trail[S.trail.length-1]; g.fillStyle='#fff'; g.beginPath(); g.arc(T.x(p[0]),T.y(p[1]),5,0,7); g.fill(); }
}

function drawSide(){
  const c=document.getElementById('side'), g=c.getContext('2d'); g.clearRect(0,0,c.width,c.height);
  const W=c.width,H=c.height, X=x=> x/32*W, Z=z=> H-10-(z/5)*(H-20);
  g.fillStyle='rgba(90,209,122,0.12)'; g.fillRect(0,Z(2.5),W,Z(0.8)-Z(2.5));
  g.strokeStyle=css('--bad'); g.beginPath(); g.moveTo(0,Z(4)); g.lineTo(W,Z(4)); g.stroke();
  g.fillStyle=css('--mute'); g.fillText('4 m ceiling',6,Z(4)-4); g.fillText('0.8–2.5 m band',6,Z(2.5)-4);
  if(S.trail.length){ g.strokeStyle=css('--acc'); g.lineWidth=2; g.beginPath();
    S.trail.forEach((p,i)=> i? g.lineTo(X(p[0]),Z(p[2])) : g.moveTo(X(p[0]),Z(p[2]))); g.stroke(); }
}

function depthColor(d){ const t=Math.max(0,Math.min(1,(d-0.3)/5.7)); // near = red, far = dark blue
  const r=Math.round(255*(1-t)), gr=Math.round(160*(1-Math.abs(t-0.35)*2.2)), b=Math.round(80+150*t); return `rgb(${r},${Math.max(0,gr)},${b})`; }

function drawGrid(){
  const c=document.getElementById('grid'), g=c.getContext('2d'); g.clearRect(0,0,c.width,c.height); if(!S.grid) return;
  const cw=c.width/16, ch=c.height/12; g.font='11px system-ui'; g.textAlign='center'; g.textBaseline='middle';
  for(let r=0;r<12;r++) for(let k=0;k<16;k++){ const obs=S.grid[r*16+k], d=3/(obs+0.6);
    g.fillStyle=depthColor(d); g.fillRect(k*cw,r*ch,cw-1,ch-1); g.fillStyle='rgba(255,255,255,.85)'; if(d<9.5) g.fillText(d.toFixed(1),k*cw+cw/2,r*ch+ch/2); }
}

function drawHist(){
  const c=document.getElementById('hist'), g=c.getContext('2d'); g.clearRect(0,0,c.width,c.height); const h=S.hist; if(h.length<2) return;
  const W=c.width,H=c.height, t0=h[0].t, t1=h[h.length-1].t||t0+1, X=t=> (t-t0)/Math.max(1e-6,t1-t0)*W, Y=v=> H-8-v/7*(H-16);
  [['v',css('--acc')],['a','#ffb84d']].forEach(([k,col])=>{ g.strokeStyle=col; g.lineWidth=1.8; g.beginPath(); h.forEach((p,i)=> i? g.lineTo(X(p.t),Y(p[k])) : g.moveTo(X(p.t),Y(p[k]))); g.stroke(); });
  g.fillStyle=css('--acc'); g.fillText('speed',8,14); g.fillStyle='#ffb84d'; g.fillText('|a_cmd|',60,14);
}

function stat(k,v,cls){ return `<div class="stat"><div class="k">${k}</div><div class="v ${cls||''}">${v}</div></div>`; }
function drawStats(){
  const L=S.last||{}, sp=L.v? Math.hypot(...L.v):0, p=L.p||[0,0,0], s=S.summary||{};
  const oc = s.outcome ? `<div class="outcome ${s.outcome==='success'?'success':'fail'}">${s.outcome}</div>` : '—';
  document.getElementById('stats').innerHTML = stat('sim time', (L.t||0).toFixed(1)+' s') + stat('mode', L.mode||'—') +
    stat('speed', sp.toFixed(2)+' m/s') + stat('altitude', (p[2]||0).toFixed(2)+' m') + stat('x to goal', Math.max(0,(S.world?S.world.goal[0]:26)-(p[0]||0)).toFixed(1)+' m') +
    stat('image age', L.img_age!=null? (1000*L.img_age).toFixed(0)+' ms':'—') + stat('latency p95', s.lat_p95!=null? s.lat_p95.toFixed(0)+' ms':'—') + stat('outcome', oc);
}

function redraw(){ drawMap(); drawSide(); drawGrid(); drawHist(); drawStats(); }
const H = {
  world: d=>{ S.world=d.world; S.trail=[]; S.hist=[]; S.grid=null; S.summary=null; S.last=null;
    document.getElementById('title').textContent = `${d.world.world_id} · ${d.system} · ${d.mode}`; },
  trace: d=>{ S.last=d; if(d.p){ S.trail.push(d.p); }
    if(d.mode && d.mode.startsWith('wait')) return;   // history from take-off on
    S.hist.push({t:d.t, v:d.v? Math.hypot(...d.v):0, a:d.a? Math.hypot(...d.a):0}); if(S.hist.length>600) S.hist.shift(); },
  policy: d=>{ S.grid=d.grid; },
  summary: d=>{ S.summary=d; },
};
if (location.hash === '#snapshot') {   // whole flight at once (reports, screenshots)
  fetch('/snapshot').then(r=>r.json()).then(evs=>{ evs.forEach(([k,d])=>H[k](d)); redraw(); });
} else {
  const es = new EventSource('/events');
  for (const k of Object.keys(H)) es.addEventListener(k, e=>{ H[k](JSON.parse(e.data)); if(k==='world') redraw(); });
  setInterval(redraw, 100);
}
</script></body></html>
"""


class Hub:
    """Fan-out of dashboard events to every connected browser."""

    def __init__(self):
        self.lock = threading.Lock()
        self.clients = []
        self.header = []   # events replayed to late joiners (world + history of the current flight)

    def reset(self, first_event):
        with self.lock:
            self.header = [first_event]
            for q in self.clients:
                q.append(first_event)

    def publish(self, kind, payload, keep=True):
        ev = (kind, payload)
        with self.lock:
            if keep:
                self.header.append(ev)
            for q in self.clients:
                q.append(ev)

    def subscribe(self):
        q = []
        with self.lock:
            q.extend(self.header)
            self.clients.append(q)
        return q

    def unsubscribe(self, q):
        with self.lock:
            if q in self.clients:
                self.clients.remove(q)


def make_handler(hub):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                body = PAGE.encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if self.path == "/snapshot":
                with hub.lock:
                    body = json.dumps(hub.header).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if self.path != "/events":
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            q = hub.subscribe()
            try:
                while True:
                    while q:
                        kind, payload = q.pop(0)
                        self.wfile.write(f"event: {kind}\ndata: {json.dumps(payload)}\n\n".encode())
                    self.wfile.flush()
                    time.sleep(0.05)
            except (BrokenPipeError, ConnectionResetError):
                pass
            finally:
                hub.unsubscribe(q)
    return Handler


def run_replay(hub, run_dir, speed, worlds, loop):
    world_id, _, system = Path(run_dir).name.partition("__")
    world = find_world(world_id, worlds)
    events, summary = replay_events(run_dir)
    while True:
        hub.reset(("world", dict(world=world, system=system, mode="replay")))
        t_prev = None
        for kind, payload in events:
            t = payload.get("t") or 0.0
            if t_prev is not None and t > t_prev:
                time.sleep(min(1.0, (t - t_prev) / speed))
            t_prev = t
            hub.publish(kind, payload)
        hub.publish("summary", summary)
        if not loop:
            return
        time.sleep(3.0)


def run_live(hub, batch_dir, worlds):
    current, follower = None, None
    while True:
        runs = [p for p in Path(batch_dir, "runs").glob("*__*") if p.is_dir()]
        newest = max(runs, key=lambda p: p.stat().st_mtime) if runs else None
        if newest is not None and newest != current:
            current, follower = newest, Follower(newest)
            try:
                world = find_world(follower.world_id, worlds)
            except FileNotFoundError:
                world = None
            if world is not None:
                hub.reset(("world", dict(world=world, system=follower.system, mode="live")))
        if follower is not None:
            for kind, payload in follower.poll():
                hub.publish(kind, payload)
            summ = follower.summary()
            if summ.get("outcome"):
                hub.publish("summary", summ, keep=False)
        time.sleep(0.2)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--replay", help="one flight directory: BATCH/runs/<world>__<system>")
    src.add_argument("--live", help="evaluation batch directory (contains runs/ and results/)")
    ap.add_argument("--worlds", help="extra directory holding world JSON files")
    ap.add_argument("--speed", type=float, default=1.0, help="replay speed factor")
    ap.add_argument("--once", action="store_true", help="replay once instead of looping")
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args(argv)
    hub = Hub()
    target = (lambda: run_replay(hub, a.replay, a.speed, a.worlds, not a.once)) if a.replay else \
             (lambda: run_live(hub, a.live, a.worlds))
    threading.Thread(target=target, daemon=True).start()
    server = ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(hub))
    print(f"dashboard on http://127.0.0.1:{a.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()

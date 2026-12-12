"""v7 DAgger in Gazebo: distil the GT-depth teacher into a DA2-depth student on the states the student visits.

Data: policy_io.jsonl of RGB flights on TRAIN worlds with --pair-depth (diffdodge_ros.eval --pair-depth 1). Each
frame holds the DA2 grid the student saw (`grid`, obs = 3/d - 0.6), the GT grid at the same moment (`gt_m`,
metres, ~30 ms older image) and the 17-dim state. The teacher label is teacher(GT obs, state): what the
privileged policy would command at that state. Frames after the scored end of a collision flight are dropped.

Loss (actions divided by a_scale): huber(student(DA2), label) + w_anchor * huber(student(GT), label), the anchor
keeps the oracle behaviour of the shared network. Validation holds out whole flights.

python -m diffdodge.dagger --data RUN_DIR [RUN_DIR ...] --teacher CKPT --init CKPT --out CKPT_DIR
"""
import argparse
import glob
import json
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from .eval_sim import load_policy
from .policy import Actor, stack_frames, widen_input
from .train_bptt import sha256_state


def load_flights(roots):
    """-> list of (flight_id, grid [N,1,12,16], gt_obs [N,1,12,16], state [N,17])."""
    out = []
    for root in roots:
        for res in sorted(glob.glob(f"{root}/**/results/*.json", recursive=True)):
            r = json.loads(Path(res).read_text())
            if r["outcome"] == "infra_error":
                continue
            run = Path(res).parent.parent / r["run_dir"]
            io, summ = run / "policy_io.jsonl", run / "node_summary.json"
            if not io.is_file() or not summ.is_file():
                continue
            t0 = json.loads(summ.read_text()).get("t0_sim")
            t_end = r["t_sim"] if r["outcome"] in ("collision", "safety_abort") else float("inf")
            g, gt, st = [], [], []
            for line in io.open():
                f = json.loads(line)
                if "gt_m" not in f or (t0 is not None and f["t"] - t0 > t_end):
                    continue
                g.append(f["grid"]), gt.append(f["gt_m"]), st.append(f["state"])
            if len(g) < 5:
                continue
            gt_obs = 3.0 / torch.tensor(gt).clamp(min=1e-3) - 0.6
            out.append((f"{Path(root).name}/{r['run_id']}", torch.tensor(g).view(-1, 1, 12, 16),
                        gt_obs.view(-1, 1, 12, 16), torch.tensor(st)))
    return out


def near_weight(gt_obs, w_near, d_near=2.0):
    """Upweight frames with a GT obstacle closer than d_near in the central rows (where the dodge happens)."""
    if w_near <= 0:
        return torch.ones(gt_obs.shape[0])
    near = (gt_obs[:, 0, 3:9] > 3.0 / d_near - 0.6).flatten(1).any(1)
    return 1.0 + w_near * near.float()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--teacher", type=Path, required=True)
    ap.add_argument("--init", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--w-anchor", type=float, default=0.5)
    ap.add_argument("--w-near", type=float, default=2.0)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--stack", type=int, default=1, help="frame stack k (policy.json frame_stack); 1 = single frame")
    ap.add_argument("--stride", type=int, default=3, help="policy ticks between stacked frames")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    dev = torch.device(a.device if torch.cuda.is_available() else "cpu")
    teacher, _, _, _ = load_policy(a.teacher, dev)
    student, _, meta, _ = load_policy(a.init, dev)
    k_init = int((meta.get("frame_stack") or {}).get("k", 1))
    if a.stack != k_init:
        if k_init != 1:
            raise ValueError("can only widen a single-frame init")
        sd = widen_input({k: v.cpu() for k, v in student.state_dict().items()}, a.stack)
        student = Actor(a_max_xy=float(student.a_scale[0]), a_max_z=float(student.a_scale[2]), in_ch=a.stack)
        student.load_state_dict(sd)
        student.to(dev)
    student.train()
    flights = load_flights(a.data)
    if a.stack > 1:   # channel 0 = current frame (teacher input), the rest = history of the same flight
        flights = [(n, stack_frames(g, a.stack, a.stride), stack_frames(gt, a.stack, a.stride), st)
                   for n, g, gt, st in flights]
    random.Random(a.seed).shuffle(flights)
    n_val = max(1, int(len(flights) * a.val_frac))
    cat = lambda fs, i: torch.cat([f[i] for f in fs]).to(dev)
    val, tr = flights[:n_val], flights[n_val:]
    G, GT, S = cat(tr, 1), cat(tr, 2), cat(tr, 3)
    vG, vGT, vS = cat(val, 1), cat(val, 2), cat(val, 3)
    with torch.no_grad():
        scale = teacher.a_scale
        Y = torch.cat([teacher(GT[i:i + 4096, :1], S[i:i + 4096]) for i in range(0, len(S), 4096)]) / scale
        vY = teacher(vGT[:, :1], vS) / scale
    W = near_weight(GT.cpu(), a.w_near).to(dev)
    print(f"flights train {len(tr)} val {len(val)} | frames train {len(S)} val {len(vS)} | near frac "
          f"{float((W > 1).float().mean()):.2f}", flush=True)
    opt = torch.optim.Adam(student.parameters(), lr=a.lr)

    def val_loss():
        student.eval()
        with torch.no_grad():
            d = F.smooth_l1_loss(student(vG, vS) / scale, vY, beta=0.1).item()
            g = F.smooth_l1_loss(student(vGT, vS) / scale, vY, beta=0.1).item()
        student.train()
        return d, g

    d0, g0 = val_loss()
    print(f"epoch 0 val da2 {d0:.4f} gt {g0:.4f}", flush=True)
    best, best_sd, log = d0, {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}, []
    t0 = time.time()
    for ep in range(1, a.epochs + 1):
        perm = torch.randperm(len(S), device=dev)
        tot = 0.0
        for i in range(0, len(S), a.batch):
            idx = perm[i:i + a.batch]
            w = W[idx][:, None]
            l_d = (F.smooth_l1_loss(student(G[idx], S[idx]) / scale, Y[idx], beta=0.1, reduction="none") * w).mean()
            l_g = (F.smooth_l1_loss(student(GT[idx], S[idx]) / scale, Y[idx], beta=0.1, reduction="none") * w).mean()
            loss = l_d + a.w_anchor * l_g
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            opt.step()
            tot += loss.item() * len(idx)
        d, g = val_loss()
        log.append(dict(epoch=ep, train=tot / len(S), val_da2=d, val_gt=g))
        print(f"epoch {ep} train {tot / len(S):.4f} val da2 {d:.4f} gt {g:.4f}", flush=True)
        if d < best:
            best, best_sd = d, {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}
    a.out.mkdir(parents=True, exist_ok=True)
    torch.save(best_sd, a.out / "best.pt")
    if a.stack > 1:
        meta["frame_stack"] = dict(k=a.stack, stride=a.stride)
    meta = dict(meta, sha256=sha256_state(torch.load(a.out / "best.pt", map_location="cpu")), init_from=str(a.init), noise="dagger",
                noise_meta=dict(data=a.data, teacher=str(a.teacher), epochs=a.epochs, lr=a.lr,
                                w_anchor=a.w_anchor, w_near=a.w_near, n_flights=len(flights),
                                n_frames=len(S) + len(vS), val_da2_init=d0, val_da2_best=best,
                                wall_s=round(time.time() - t0, 1)))
    (a.out / "policy.json").write_text(json.dumps(meta, indent=1))
    (a.out / "log.jsonl").write_text("\n".join(json.dumps(r) for r in log) + "\n")
    print(f"saved {a.out} val da2 {d0:.4f} -> {best:.4f}")


if __name__ == "__main__":
    main()

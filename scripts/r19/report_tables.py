"""Markdown tables for the report from the R19 SITL analyses (descriptive; the tests themselves are analyze_devI.py).

usage: python -m scripts.r19.report_tables [SET ...]     (default: every SET with results/{SET}_result.json)
Prints, per SET: the rows of report Table 4.10 (H-N1 / H-N2 with the paired counts, p and Newcombe CI), a per-arm
table for appendix D.4 (success with Wilson 95 %, collision / ceiling / timeout, failure classes from
results/fm_{SET}.json) and the run conditions (dropped pairs, reruns, latency). Only pairs used in the tests count.
"""
import json
from pathlib import Path
import statistics
import sys

from diffdodge.evaluate import wilson

ROOT = Path(__file__).resolve().parents[2]
NAME = {"H1": "H-N1: độ sâu thật", "H2": "H-N2: RGB"}
ARM = {"oracle_x": ("`v4c32`", "độ sâu thật"), "oracle": ("chính sách mới", "độ sâu thật"),
       "rgb_gauss": ("`v4c32`", "DA2 + α = 0,05"), "rgb_ppo": ("chính sách mới", "DA2 + α = 0,1")}
SETNAME = {"devI": "devI", "test5": "`test5`"}
# arm ids stay internal: in the report `rgb_ppo` already names PPO v2 + DA2 (test2), so print descriptive labels only
SHORT = {"oracle_x": "oracle cũ", "oracle": "oracle mới", "rgb_gauss": "RGB cũ", "rgb_ppo": "RGB mới"}


def vn(x, nd=1):
    return f"{x:.{nd}f}".replace(".", ",").replace("-", "−")


def sg(x):
    return ("+" if x >= 0 else "−") + vn(abs(x))


def pv(p):
    if p < 1e-4:
        m, e = f"{p:.1e}".split("e")
        return f"${m.replace('.', '{,}')} \\cdot 10^{{{int(e)}}}$"
    return vn(p, 4 if p < 0.001 else 3 if p < 0.01 else 2 if p >= 0.1 else 3)


def load(s):
    res = json.loads((ROOT / f"results/{s}_result.json").read_text())
    fmp = ROOT / f"results/fm_{s}.json"
    fm = json.loads(fmp.read_text()) if fmp.is_file() else {"runs": []}
    return res, fm


def arm_rows(res, fm):
    batch = {"main": Path(res["main"]).name, "rerun": Path(res["rerun"]).name if res.get("rerun") else None}
    cls = {(r["batch"], r["world_id"], r["system"]): r["class"] for r in fm["runs"]}
    out = {}
    for h in ("H1", "H2"):
        r = res["result"][h]
        for k, arm in ((1, r["base"]), (0, r["new"])):
            labs = [(w, v[k], v[2]) for w, v in sorted(r["table"].items())]
            n = len(labs); ok = sum(lab == "success" for _, lab, _ in labs)
            c = {"collision": 0, "ceiling": 0, "timeout": 0, "abort": 0}
            fcls = {}
            for w, lab, src in labs:
                if lab == "success":
                    continue
                c[lab if lab in c else "abort"] += 1
                f = cls.get((batch[src], w, arm))
                if f and lab != "ceiling":
                    fcls[f] = fcls.get(f, 0) + 1
            out[arm] = dict(n=n, ok=ok, wil=wilson(ok, n), cnt=c, fcls=fcls, rerun=sum(src == "rerun" for _, _, src in labs))
    return out


def latency(root, arms):
    lat = {a: [] for a in arms}
    for f in (Path(root) / "results").glob("*.json"):
        r = json.loads(f.read_text())
        if r.get("system") in lat and r.get("lat_p95") is not None:
            lat[r["system"]].append(r["lat_p95"])
    return {a: (statistics.median(v), max(v)) if v else None for a, v in lat.items()}


def main(sets):
    sets = sets or [s for s in ("devI", "test5") if (ROOT / f"results/{s}_result.json").is_file()]
    print("**Bảng 4.10 (hàng).**\n")
    print("| Tập | So sánh | Hệ cũ | Hệ mới | Chỉ mới / chỉ cũ thắng | $p$ một phía | Hiệu, Newcombe 95 % | Kết luận |")
    print("|---|---|---:|---:|---:|---:|---|---|")
    for s in sets:
        res, _ = load(s)
        for h in ("H1", "H2"):
            r = res["result"][h]; n = r["n"]
            kn, kb = r["labels"][r["new"]].get("success", 0), r["labels"][r["base"]].get("success", 0)
            lo, hi = r["ci95"]
            print(f"| {SETNAME.get(s, s)} | {NAME[h]} | {kb}/{n} | {kn}/{n} | {r['b']} / {r['c']} | {pv(r['p'])} | "
                  f"{sg(100 * r['diff'])} [{sg(100 * lo)}; {sg(100 * hi)}] | "
                  f"{'**Đạt**' if r['rejected'] else 'Không đạt'} |")
    for s in sets:
        res, fm = load(s)
        rows = arm_rows(res, fm)
        print(f"\n**{s}: từng nhánh (chỉ các cặp dùng trong phép kiểm).**\n")
        print("| Chính sách | Độ sâu | Thành công | Wilson 95 % | Va chạm | Vượt trần | Hết giờ | Va khi vượt cao | Va bên hông | Va trực diện | Chạm đất |")
        print("|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|")
        for arm in ("oracle_x", "oracle", "rgb_gauss", "rgb_ppo"):
            if arm not in rows:
                continue
            a = rows[arm]; f = a["fcls"]; lo, hi = a["wil"]
            print(f"| {ARM[arm][0]} | {ARM[arm][1]} | {a['ok']}/{a['n']} ({vn(100 * a['ok'] / a['n'])} %) | "
                  f"{vn(100 * lo)}–{vn(100 * hi)} % | {a['cnt']['collision']} | {a['cnt']['ceiling']} | {a['cnt']['timeout']} | "
                  f"{f.get('overhead', 0)} | {f.get('side_seen', 0) + f.get('side_unseen', 0)} | {f.get('frontal', 0)} | {f.get('ground', 0)} |")
        lat = latency(res["main"], rows)
        print("\nĐiều kiện chạy: " + "; ".join(
            f"{NAME[h].split(':')[0]} dùng {res['result'][h]['n']} cặp, loại {len(res['result'][h]['dropped'])}" for h in ("H1", "H2")) +
              "; số cặp lấy từ lượt chạy lại: " + ", ".join(f"{SHORT[a]} {rows[a]['rerun']}" for a in rows) +
              "; lat_p95 lượt đầu (trung vị / lớn nhất, ms): " +
              ", ".join(f"{SHORT[a]} {vn(v[0])} / {vn(v[1])}" for a, v in lat.items() if v) + ".")


if __name__ == "__main__":
    main(sys.argv[1:])

"""Draw paired outcomes and the independent frame-delay stress test."""
import json
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results/replay"


def main():
    results = json.loads((DATA / "paired.json").read_text())["primary"]
    stress = json.loads((DATA / "stale.json").read_text())
    ink, green, orange, grey = "#173653", "#00796e", "#b44727", "#687b90"
    plt.rcParams.update({"font.size": 10, "text.color": ink, "axes.labelcolor": ink,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#bfcad3", "xtick.color": ink, "ytick.color": ink})
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4), layout="constrained",
                                    gridspec_kw={"wspace": 0.08})
    colors = [green, orange, grey, ink]
    bottom = [0, 0]
    for metric, color in zip(("success", "collision", "timeout", "safety_abort"), colors):
        values = [results["counts"][a].get(metric, 0) for a in ("rgb_raw", "rgb_conf")]
        bars = left.barh(["Raw", "Calibrated"], values, height=.48, left=bottom,
                         color=color, label=metric.replace("_"," ").capitalize())
        left.bar_label(bars, labels=[str(v) if v>1 else "" for v in values],
                       label_type="center", color="white", weight="bold")
        bottom = [a+b for a,b in zip(bottom, values)]
    left.set(xlim=(0, 98), ylim=(1.93, -0.6), xlabel="Paired worlds (98)")
    left.set_xticks([0,20,40,60,80,98])
    left.legend(loc="lower left", frameon=False, ncol=2, fontsize=9)
    left.set_title("A   |   Recorded PX4 SITL outcomes", loc="left", weight="bold", pad=12)
    for key, name, color, marker in [("teacher", "Teacher", ink, "o"),
                                     ("aggregate_0", "Student, aggregated", green, "s"),
                                     ("teacher_only_0", "Student, teacher data", orange, "^")]:
        values = [stress["runs"][key][str(i)]["counts"]["success"] for i in range(4)]
        right.plot(range(4), values, marker=marker, color=color, label=name, lw=2)
    right.set(xlabel="Additional depth delay at 15 Hz (ms)", ylabel="Worlds completed / 100",
              ylim=(45, 92))
    right.set_xticks(range(4), ["0", "67", "133", "200"])
    right.legend(loc="lower left", frameon=False, fontsize=9)
    right.set_title("B   |   Point-mass simulation, seed 0", loc="left", weight="bold", pad=12)
    fig.savefig(ROOT / "docs/learning.png", dpi=130)


if __name__ == "__main__":
    main()

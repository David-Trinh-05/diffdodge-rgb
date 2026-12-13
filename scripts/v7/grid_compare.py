"""v10: DA2 ft_v3b (raw / delta / conformal) vs TinyGrid on capture_flight/dev with tinygrid.grid_metrics."""
import json, sys
import numpy as np, torch
from PIL import Image
from diffdodge import tinygrid as T
from diffdodge.da2 import infer
from diffdodge.depth_proc import depth_proc

D = "/home/sup/data/diffdodge"
files = T.frames([T.DEV_ROOT])
gt = torch.stack([T.GridPairs(files)[i][1] for i in range(len(files))])
m = infer.load_model(f"{D}/da2/ft_v3b/best.pt")
with torch.no_grad():
    da2 = torch.stack([infer.predict(m, np.array(Image.open(f).convert("RGB")))[0].float().cpu() for f in files])
C = json.load(open(f"{D}/da2/conformal_ft_v3b.json")); edges = torch.tensor(C["bins"])
def conf(d, q):
    q = torch.tensor(q); return d / q[torch.bucketize(d, edges, right=True).clamp(1, len(q)) - 1]
rows = {"DA2 raw": da2, "DA2 δ=0.1": (da2 - 0.1).clamp(min=0.3), "DA2 α=0.1": conf(da2, C["0.1"]), "DA2 α=0.05": conf(da2, C["0.05"])}
for k, d in rows.items():
    print(k, json.dumps({a: round(b, 3) for a, b in T.grid_metrics(depth_proc(d, 20), gt).items()}))
for ck in sys.argv[1:]:
    tg = T.load(ck); P = []
    with torch.no_grad():
        for i in range(0, len(files), 32):
            P.append(tg(torch.stack([T.GridPairs(files)[j][0] for j in range(i, min(i + 32, len(files)))]).cuda()).cpu())
    print(ck.split("/")[-2], json.dumps({a: round(b, 3) for a, b in T.grid_metrics(torch.cat(P), gt).items()}))

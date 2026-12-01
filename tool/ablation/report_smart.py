"""Report for the smart sweep: per group heatmaps of log10(err/base) and the packet buffer study."""
import os, json, glob
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import abl
from smart_sweep import OUT, GROUPS

FIG = os.path.join(abl.HERE, "figs_smart"); os.makedirs(FIG, exist_ok=True)

def load(cdir):
    plan = json.load(open(os.path.join(cdir, "plan.json")))
    res = {}
    for v in plan["variants"]:
        f = os.path.join(cdir, v["alias"], "errors.json")
        if os.path.exists(f):
            r = json.load(open(f))[-1]
            res[(v["group"], v["mode"], v["integ"], v["label"])] = r
    return plan["groups"], res

def short(name):
    return name.replace("_L2_n1_dt1", "").replace("_buf", "").replace("_th", " θ").replace("_k", " k")

cases = sorted(d for d in glob.glob(os.path.join(OUT, "*")) if os.path.exists(os.path.join(d, "plan.json")) and "_buf" not in d)
data = {os.path.basename(c): load(c) for c in cases}
md = []
for metric in ("fine_psiL2", "fine_rhoL2"):
    for grp in ("ghost", "restrict", "pot", "floor"):
        cs = [c for c, (g, _) in data.items() if grp in g]
        if not cs:
            continue
        labels = [l for l, _, _ in GROUPS[grp]]
        fig, axs = plt.subplots(1, 4, figsize=(4.2 * 4, 0.45 * len(labels) + 2.5), sharey=True)
        for ax, (mode, integ) in zip(axs, [("ctx", "DK"), ("ctx", "KDK"), ("iso", "DK"), ("iso", "KDK")]):
            M = np.full((len(labels), len(cs)), np.nan)
            for j, c in enumerate(cs):
                res = data[c][1]; b = res.get((grp, mode, integ, "base"))
                for i, l in enumerate(labels):
                    r = res.get((grp, mode, integ, l))
                    if r and b and b[metric] > 0:
                        M[i, j] = np.log10(r[metric] / b[metric])
            im = ax.imshow(M, cmap="RdBu_r", vmin=-1.5, vmax=1.5, aspect="auto")
            for i in range(M.shape[0]):
                for j in range(M.shape[1]):
                    if np.isfinite(M[i, j]):
                        ax.text(j, i, f"{10**M[i,j]:.2g}", ha="center", va="center", fontsize=6.5)
            ax.set_xticks(range(len(cs))); ax.set_xticklabels([short(c) for c in cs], rotation=60, ha="right", fontsize=7)
            ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels, fontsize=8)
            ax.set_title(f"{integ}, {'in context (no oracles)' if mode == 'ctx' else 'isolated (other comps exact)'}", fontsize=9)
        fig.colorbar(im, ax=axs, fraction=0.02, label="log10(error / base)")
        fig.suptitle(f"{grp} options: {metric} relative to production default (base); blue = better", fontsize=11)
        fig.savefig(f"{FIG}/heat_{grp}_{metric}.png", dpi=85, bbox_inches="tight"); plt.close(fig)
        # markdown: absolute base errors and best option per case (KDK ctx / iso)
        if metric == "fine_psiL2":
            md.append(f"\n### {grp}\n| case | KDK ctx base | best ctx option (ratio) | KDK iso base | best iso option (ratio) | DK ctx base | best DK ctx (ratio) |\n|---|---|---|---|---|---|---|")
            for c in cs:
                res = data[c][1]; row = [short(c)]
                for mode, integ in (("ctx", "KDK"), ("iso", "KDK"), ("ctx", "DK")):
                    b = res.get((grp, mode, integ, "base"))
                    opts = [(res[(grp, mode, integ, l)][metric] / b[metric], l) for l in labels if (grp, mode, integ, l) in res and l != "base"]
                    best = min(opts) if opts else (np.nan, "-")
                    row += [f"{b[metric]:.1e}" if b else "-", f"{best[1]} ({best[0]:.2f})"]
                md.append("| " + " | ".join(row) + " |")
open(f"{FIG}/summary.md", "w").write("\n".join(md) + "\n")
print("\n".join(md))

# buffer study
bufs = sorted(glob.glob(os.path.join(OUT, "*_buf*")))
if bufs:
    fig, axs = plt.subplots(1, 4, figsize=(18, 4), sharey=False)
    for ax, (k, th) in zip(axs, [(4, 0.0), (4, 0.785), (12, 0.0), (12, 0.785)]):
        for lab, ls in (("base", "o-"), ("ph0_int8", "s--"), ("ph1_int6", "^-"), ("ph1_int8", "d--")):
            for mode, col in (("ctx", "C0"), ("iso", "C3")):
                xs, ys = [], []
                for off in (0, 4, 8, 16):
                    d = [b for b in bufs if f"packet_k{k}_th{th:g}_" in b and b.endswith(f"_buf_off{off}" if off else "_buf")]
                    if not d: continue
                    _, res = load(d[0]); r = res.get(("ghost_buf", mode, "KDK", lab))
                    if r: xs.append(off); ys.append(r["fine_psiL2"])
                ax.semilogy(xs, ys, ls, color=col, label=f"{lab} {mode}", ms=4)
        ax.set_title(f"packet k{k} θ{th:g}, KDK"); ax.set_xlabel("packet centre inside L2 by [L2 cells]"); ax.grid(alpha=0.3)
    axs[0].set_ylabel("fine psi L2 after 1 step"); axs[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(f"{FIG}/buffer_packet.png", dpi=85)

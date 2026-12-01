"""Quick-suite report: budget table (fine-level metric), share chart, check figures."""
import os, sys, json
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import abl, analyze as A, plots
from quick import cases, OUT

nsteps = int(sys.argv[1]) if len(sys.argv) > 1 else 1
FIG = os.path.join(abl.HERE, f"figs_quick_n{nsteps}"); os.makedirs(FIG, exist_ok=True)
COLS = {"ghost": "#d95f02", "restrict": "#7570b3", "pot": "#1b9e77", "floor": "#999999"}

rows = []
lines = ["| case | integ | fine total | ghost | restrict | pot | floor (all exact) | L0 leaf | global | fine band / interior |", "|" + "---|" * 10]
for c in cases(nsteps):
    cdir = os.path.join(OUT, c["name"]); B = A.budget(cdir, c["G"])
    rows.append((c, B))
    for integ in ("DK", "KDK"):
        b = B[integ]; d = json.load(open(f"{cdir}/{integ}_g0r0p0/errors.json"))[-1]
        pot = f"{b['pot']:+.1e}" if "pot" in b else "–"
        lines.append(f"| {c['kind']} k{c['k']} θ{c['theta']:g} | {integ} | {b['total']:.1e} | {b['ghost']:+.1e} | {b['restrict']:+.1e} | {pot} | "
                     f"{b['floor']:.1e} | {d['L0_psiL2']:.1e} | {d['psiL2']:.1e} | {d['fine_band_psiL2']:.1e} / {d['fine_int_psiL2']:.1e} |")
open(f"{FIG}/budget_table.md", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))

fig, axs = plt.subplots(2, 3, figsize=(20, 8), gridspec_kw={"height_ratios": [1, 1.3]})
for j, kind in enumerate(("wave", "packet", "granule")):
    sel = [(c, B) for c, B in rows if c["kind"] == kind]
    x = 0; ticks = []
    for c, B in sel:
        for integ in ("DK", "KDK"):
            b = B[integ]
            axs[0, j].semilogy(x, b["total"], "ko", ms=6, label="total (GAMER default)" if x == 0 else None)
            axs[0, j].semilogy(x, b["floor"], "s", color=COLS["floor"], ms=6, label="floor (all oracles)" if x == 0 else None)
            bottom_p = bottom_n = 0.0
            for comp in ("floor", "pot", "restrict", "ghost"):
                v = (b.get(comp) or 0.0) / b["total"]
                if v >= 0:
                    axs[1, j].bar(x, v, bottom=bottom_p, color=COLS[comp], width=0.8, label=comp if x == 0 else None); bottom_p += v
                else:
                    axs[1, j].bar(x, v, bottom=bottom_n, color=COLS[comp], width=0.8, hatch="//", edgecolor="k"); bottom_n += v
            ticks.append((x, f"{integ}\nk{c['k']} θ{c['theta']:g}")); x += 1
        x += 0.7
    for a in axs[:, j]:
        a.set_xticks([t[0] for t in ticks]); a.set_xticklabels([t[1] for t in ticks], fontsize=7)
    axs[0, j].set_title(f"{kind}: fine-level (L1+L2) psi L2 after {nsteps} base step(s)")
    axs[0, j].grid(alpha=0.3)
    axs[1, j].axhline(0, color="k", lw=0.8); axs[1, j].axhline(1, color="k", lw=0.5, ls=":")
    axs[1, j].set_ylabel("share of total (Shapley; hatched = negative)")
axs[0, 0].legend(fontsize=8); axs[1, 0].legend(fontsize=8)
fig.tight_layout(); fig.savefig(f"{FIG}/budget_shares.png", dpi=85)

for c, B in rows:
    cdir = os.path.join(OUT, c["name"]); hats, _ = abl.prepare_case(c, cdir, tables=False)
    plots.check_figure(c, f"{cdir}/KDK_g0r0p0", hats, f"{FIG}/check_{c['name']}.png", title="KDK default")

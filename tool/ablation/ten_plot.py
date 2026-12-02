"""Per-step error curves for runs_ten cases."""
import os, sys, json, glob
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
M = [("fine_psiL2", "ψ"), ("fine_rhoL2", "density"), ("fine_psiL2_dephased", "ψ, level phase removed"), ("dmass", "|mass change|")]
def plot(cdir, out):
    fig, axs = plt.subplots(1, 4, figsize=(20, 4))
    for f in sorted(glob.glob(os.path.join(cdir, "*", "errors.json"))):
        rows = json.load(open(f)); n = os.path.basename(os.path.dirname(f))
        if not rows: continue
        ls = "--" if n.startswith("prod") or n.startswith("DK") else "-"
        for ax, (m, lab) in zip(axs, M):
            ax.semilogy([r["step"] for r in rows[1:]], [abs(r[m]) + 1e-16 for r in rows[1:]], ls, marker=".", label=n); ax.set_title(lab)
    axs[0].legend(fontsize=8); fig.suptitle(os.path.basename(cdir)); fig.tight_layout(); fig.savefig(out, dpi=80); plt.close(fig)
if __name__ == "__main__":
    os.makedirs("figs_ten", exist_ok=True)
    for cdir in sorted(glob.glob("runs_ten/*")):
        if len(sys.argv) > 1 and sys.argv[1] not in cdir: continue
        plot(cdir, f"figs_ten/{os.path.basename(cdir)}.png")

"""Visual checks: z-mid slices of GAMER composite vs reference (density, phase, error, level map)."""
import os, glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import abl

def composite_slice(d, hat, case, axis_z=None):
    abl.use_case(case)
    nlev = case["nlev"]; Nf = abl.nlev_cells(nlev)
    kf = Nf // 2 if axis_z is None else axis_z
    img = np.full((Nf, Nf), np.nan, complex); ref = np.full((Nf, Nf), np.nan, complex)
    lvm = np.full((Nf, Nf), -1.0)
    ecache = {}
    for l in range(nlev + 1):
        A = abl.level_arrays(d, l)
        if A is None:
            continue
        s = 2**(nlev - l)
        kl = (kf // s) - A["start"][2]
        if kl < 0 or kl >= A["size"][2]:
            continue
        R = abl.eval_box(hat, abl.nlev_cells(l), A["start"], A["size"], cache=ecache)
        leaf = A["leaf"][:, :, kl]
        for i, j in zip(*np.where(leaf)):
            I = (A["start"][0] + i) * s; J = (A["start"][1] + j) * s
            img[I:I + s, J:J + s] = A["psi"][i, j, kl]
            ref[I:I + s, J:J + s] = R[i, j, kl]
            lvm[I:I + s, J:J + s] = l
    return img, ref, lvm

def draw_boxes(ax, case):
    abl.use_case(case)
    for l in range(1, case["nlev"] + 1):
        a, b = abl.region(l); a /= abl.nlev_cells(l); b /= abl.nlev_cells(l)
        ax.plot([a, b, b, a, a], [a, a, b, b, a], "w--", lw=0.6)

def check_figure(case, rdir, hats, out, steps=None, title=""):
    files = sorted(glob.glob(os.path.join(rdir, "Data_??????")))
    ds = [abl.load_dump(f) for f in files]
    if steps is None:
        steps = [0, len(ds) - 1]
    fig, axs = plt.subplots(len(steps), 6, figsize=(21, 3.6 * len(steps)), squeeze=False)
    ext = (0, 1, 0, 1)
    for r, si in enumerate(steps):
        d = ds[si]; i = int(round(d["t"] / case["dt0"]))
        img, ref, lvm = composite_slice(d, hats[i], case)
        rho, rr = np.abs(img)**2, np.abs(ref)**2
        vmin, vmax = np.nanmin(rr), np.nanmax(rr)
        err = np.abs(img - ref) / np.sqrt(np.nanmean(np.abs(ref)**2))
        panels = [(rho.T, "GAMER |psi|^2", "viridis", (vmin, vmax)), (rr.T, "reference |psi|^2", "viridis", (vmin, vmax)),
                  (np.angle(img).T, "GAMER phase", "twilight", (-np.pi, np.pi)), (np.angle(ref).T, "reference phase", "twilight", (-np.pi, np.pi)),
                  (np.log10(err + 1e-18).T, "log10 |dpsi|/rms(psi)", "magma", (np.log10(np.nanmax(err) + 1e-18) - 5, np.log10(np.nanmax(err) + 1e-18))),
                  (lvm.T, "level", "Greys", (-0.5, case["nlev"] + 0.5))]
        for c, (a, t, cm, (lo, hi)) in enumerate(panels):
            ax = axs[r, c]
            im = ax.imshow(a, origin="lower", extent=ext, cmap=cm, vmin=lo, vmax=hi, interpolation="nearest")
            draw_boxes(ax, case)
            ax.set_title(f"step {i}: {t}", fontsize=9); ax.set_xticks([]); ax.set_yticks([])
            plt.colorbar(im, ax=ax, fraction=0.046)
    fig.suptitle(f"{case['name']} {title}  (z-mid slice; dashed: refined regions)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=80)
    plt.close(fig)
    return out

"""Collect all campaign results into report/report_data.json for the HTML report."""
import os, json, glob, itertools
import abl, problems as P
from quick import cases as quick_cases, OUT as QOUT
from smart_sweep import OUT as SOUT, GROUPS

METRICS = ("fine_psiL2", "fine_rhoL2", "fine_psiL2_dephased", "psiL2", "L0_psiL2", "L1_psiL2", "L2_psiL2",
           "fine_band_psiL2", "fine_int_psiL2", "dmass")
COMP = ("ghost", "restrict", "pot")

def rowmetrics(r):
    return {m: r.get(m) for m in METRICS}

def oracle_errs(cdir, integ):
    out = {}
    for g, r, p in itertools.product((0, 1), repeat=3):
        f = os.path.join(cdir, f"{integ}_g{g}r{r}p{p}", "errors.json")
        if os.path.exists(f):
            out[f"g{g}r{r}p{p}"] = rowmetrics(json.load(open(f))[-1])
    return out

def main():
    data = {"cases": [], "sweep": [], "buffer": []}
    for c in quick_cases(1):
        cdir = os.path.join(QOUT, c["name"])
        if not os.path.isdir(cdir):
            continue
        ppw = [round(32 * 2**l / (sum(x * x for x in P.OBLIQUE[c["k"]]) ** 0.5), 1) for l in range(3)]
        data["cases"].append(dict(name=c["name"], kind=c["kind"], k=c["k"], theta=c["theta"], G=c["G"], ppw=ppw,
                                  oracles={i: oracle_errs(cdir, i) for i in ("DK", "KDK")}))
    for cdir in sorted(glob.glob(os.path.join(SOUT, "*"))):
        pf = os.path.join(cdir, "plan.json")
        if not os.path.exists(pf):
            continue
        plan = json.load(open(pf)); res = []
        for v in plan["variants"]:
            f = os.path.join(cdir, v["alias"], "errors.json")
            if os.path.exists(f):
                rows = json.load(open(f))
                if rows:
                    res.append(dict(group=v["group"], mode=v["mode"], integ=v["integ"], label=v["label"], **rowmetrics(rows[-1])))
        entry = dict(name=os.path.basename(cdir), groups=plan["groups"], results=res)
        (data["buffer"] if "_buf" in cdir else data["sweep"]).append(entry)
    data["group_options"] = {g: [l for l, _, _ in v] for g, v in GROUPS.items()}
    os.makedirs(os.path.join(abl.HERE, "report"), exist_ok=True)
    json.dump(data, open(os.path.join(abl.HERE, "report", "report_data.json"), "w"))
    print(len(data["cases"]), "cases,", len(data["sweep"]), "sweep cases,", len(data["buffer"]), "buffer cases")

if __name__ == "__main__":
    main()

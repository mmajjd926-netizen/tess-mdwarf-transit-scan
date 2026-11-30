#!/usr/bin/env python
"""TRICERATOPS FPP/NFPP for reported candidates.
Usage: python tri.py <batch> [candidate_id ...]   (default: all not_listed + canaries in deliver/batch-N/candidates.jsonl)
Writes out/batch-N/triceratops.json; re-run aggregate.py afterwards to merge."""
import json, os, sys, warnings, contextlib, io
import numpy as np

warnings.filterwarnings("ignore")
here = os.path.dirname(os.path.abspath(__file__))


def run(row, lcfile, N=100000):
    import triceratops.triceratops as tr
    d = np.load(lcfile)
    t, f, s = d["t"], d["f"], d["s"]
    t0, dur, P = row["epoch_btjd"], row["duration_hours"] / 24, row["period_days"]
    x = (((t - t0 + 0.5 * P) % P) - 0.5 * P) if P else (t - t0)
    win = np.abs(x) < 3 * dur
    secs_in = [int(v) for v in np.unique(s[np.abs(x) < dur / 2])]
    last = None
    for sec in secs_in[::-1][:4]:  # newest sectors first (SPOC apertures most likely)
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                tg = tr.target(ID=int(row["tic_id"]), sectors=np.array([sec]))
                aps = tg.get_spoc_apertures()
            if aps[0] is None:
                last = f"no SPOC aperture S{sec}"; continue
            with contextlib.redirect_stdout(io.StringIO()):
                tg.calc_depths(tdepth=row["depth_ppm"] / 1e6, all_ap_pixels=aps)
                sig = 1.4826 * np.median(np.abs(f[~(np.abs(x) < dur)] - 1))
                Porb = P if P else [max(1.0, 2 * dur * 24 / 24 * 10), 500.0]
                tg.calc_probs(time=x[win], flux_0=f[win], flux_err_0=float(sig), P_orb=Porb, N=N,
                              exptime=600 / 86400, verbose=0)
            return dict(fpp=float(tg.FPP), nfpp=float(tg.NFPP), sector_aperture=sec, N=N)
        except Exception as ex:
            last = repr(ex)[:200]
    return dict(fpp=None, nfpp=None, error=last)


def main():
    b = int(sys.argv[1]); want = set(sys.argv[2:])
    rows = [json.loads(l) for l in open(os.path.join(here, "deliver", f"batch-{b}", "candidates.jsonl"))]
    outp = os.path.join(here, "out", f"batch-{b}", "triceratops.json")
    res = json.load(open(outp)) if os.path.exists(outp) else {}
    for r in rows:
        if want and r["candidate_id"] not in want:
            continue
        if not want and (r["candidate_id"] in res and res[r["candidate_id"]].get("fpp") is not None):
            continue
        res[r["candidate_id"]] = run(r, os.path.join(here, "out", f"batch-{b}", "lc", f"{r['tic_id']}.npz"))
        print(r["candidate_id"], res[r["candidate_id"]], flush=True)
        json.dump(res, open(outp, "w"), indent=1)


if __name__ == "__main__":
    main()

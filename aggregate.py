#!/usr/bin/env python
"""Collect per-target results of pipeline.py into the deliverables:
candidates.jsonl, scan_summary.json, vetting_plots/*.png (4 panels per not_listed candidate).

Usage: python aggregate.py <batch number> [--no-gaia]
"""
import argparse, csv, glob, json, os, sys, warnings
import numpy as np

warnings.filterwarnings("ignore")
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
from pipeline import PARAMS  # noqa: E402

SYS_WINDOW_D = float(os.environ.get("SYS_WINDOW_D", "1.0"))  # single events seen in >= SYS_MIN_TARGETS other targets within this window = FFI systematics (scattered light, momentum dumps)
SYS_MIN_TARGETS = 2
NOVEL_SINGLE_SNR = 9.0  # stricter bar for unlisted single events (red noise at Tmag 14-15)
MAX_DURATION_FACTOR = 3.0  # periodic: duration must be <= this x the central-transit duration for the star's density
NOISY_TARGET_SINGLES = 3  # > this many independent single dips above threshold => noise-dominated star
NOVEL_SINGLE_MAX_DEPTH_PPM = 100000



def _catalog_periods():
    """TIC -> list of catalogued periods (TOI + CTOI); used so that only signals matching a catalogued
    planet inherit known_toi / known_ctoi, while extra signals on a known host are vetted as new."""
    out = {}
    here = os.path.dirname(os.path.abspath(__file__))
    for name in ("toi.csv", "ctoi.csv"):
        p = os.path.join(here, name)
        if not os.path.exists(p):
            continue
        for r in csv.DictReader(open(p)):
            tic = (r.get("TIC ID") or "").strip()
            try:
                per = float(r.get("Period (days)") or r.get("Period (Days)") or "nan")
            except ValueError:
                per = float("nan")
            out.setdefault(tic, []).append(per)
    return out


def _matches_catalog(P, cat):
    return any(np.isfinite(q) and q > 0 and abs(P / q * m - 1) < 0.01 for q in cat for m in (1, 2, 0.5, 3, 1 / 3))

def gaia_neighbors(tic):
    from astroquery.mast import Catalogs
    from astroquery.gaia import Gaia
    import astropy.units as u
    from astropy.coordinates import SkyCoord
    row = Catalogs.query_criteria(catalog="Tic", ID=int(tic))[0]
    c = SkyCoord(float(row["ra"]), float(row["dec"]), unit="deg")
    try:
        Gaia.ROW_LIMIT = 200
        t = Gaia.cone_search_async(c, radius=42 * u.arcsec, columns=["source_id", "ra", "dec", "phot_g_mean_mag"]).get_results()
        src = "ESA Gaia archive"
    except Exception:  # ESA archive down -> Gaia DR3 mirror hosted at MAST
        t = Catalogs.query_region(c, radius=42 * u.arcsec, catalog="Gaia", version=3)
        src = "MAST Gaia DR3 mirror"
    out = []
    for r in t:
        s = SkyCoord(float(r["ra"]), float(r["dec"]), unit="deg")
        out.append(dict(source_id=str(r["source_id"]), sep_arcsec=float(c.separation(s).arcsec),
                        dra=float((s.ra.deg - c.ra.deg) * np.cos(c.dec.rad) * 3600), ddec=float((s.dec.deg - c.dec.deg) * 3600),
                        g=float(r["phot_g_mean_mag"]) if np.isfinite(r["phot_g_mean_mag"]) else None))
    tm = float(row["Tmag"])
    near = [o for o in out if o["sep_arcsec"] < 10 and o["g"] is not None]
    if near:  # TIC coordinates are epoch 2000; nearby M dwarfs move several arcsec -> match on brightness too
        tgt = min(near, key=lambda o: abs(o["g"] - (tm + 1.0)) + 0.1 * o["sep_arcsec"])
        for o in out:
            o["is_target"] = o is tgt
    return dict(ra=float(row["ra"]), dec=float(row["dec"]), tmag=tm, source=src, neighbors=out,
                n_neighbors_excl_target=len([o for o in out if not o.get("is_target")]))


def plot(cand, lcfile, gaia, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = np.load(lcfile)
    t, f, c1, c2, s = d["t"], d["f"], d["c1"], d["c2"], d["s"]
    t0, dur = cand["epoch_btjd"], cand["duration_hours"] / 24
    P = cand["period_days"]
    fig, ax = plt.subplots(2, 2, figsize=(12, 8))
    a = ax[0, 0]
    a.plot(t, f, ",k", alpha=0.5)
    if P:
        n = np.arange(np.floor((t.min() - t0) / P), np.ceil((t.max() - t0) / P) + 1)
        for tc in t0 + n * P:
            if t.min() <= tc <= t.max():
                a.axvline(tc, color="r", alpha=0.25, lw=0.6)
    else:
        a.axvline(t0, color="r", alpha=0.6)
    a.set(title=f"TIC {cand['tic_id']} stitched detrended flux ({len(np.unique(s))} sectors)", xlabel="BTJD", ylabel="rel. flux")
    a = ax[0, 1]
    x = (((t - t0 + 0.5 * P) % P) - 0.5 * P) if P else (t - t0)
    m = np.abs(x) < 4 * dur
    a.plot(x[m] * 24, f[m], ".k", ms=2, alpha=0.5)
    if m.sum() > 10:
        bins = np.linspace(-4 * dur, 4 * dur, 41)
        idx = np.digitize(x[m], bins)
        bx = [x[m][idx == i].mean() * 24 for i in range(1, len(bins)) if (idx == i).sum() > 0]
        by = [f[m][idx == i].mean() for i in range(1, len(bins)) if (idx == i).sum() > 0]
        a.plot(bx, by, "o", color="tab:blue", ms=4)
    dep = cand["depth_ppm"] / 1e6
    a.plot([-4 * dur * 24, -dur * 12, -dur * 12, dur * 12, dur * 12, 4 * dur * 24], [1, 1, 1 - dep, 1 - dep, 1, 1], "r-")
    a.set(title=f"{cand['transit_type']} P={P if P is None else round(P, 5)} d  depth={cand['depth_ppm']:.0f} ppm  SNR={cand['snr']:.1f}",
          xlabel="hours from mid-transit", ylabel="rel. flux")
    a = ax[1, 0]
    intr = np.abs(x) < dur / 2
    pts = []
    for sec in np.unique(s):
        ms = s == sec
        if (ms & intr).sum() >= 1 and np.isfinite(c1[ms]).any():
            dx = (np.nanmean(c1[ms & intr]) - np.nanmedian(c1[ms & ~intr])) * 21
            dy = (np.nanmean(c2[ms & intr]) - np.nanmedian(c2[ms & ~intr])) * 21
            pts.append((dx, dy, sec))
    if pts:
        pa = np.array(pts)
        a.scatter(pa[:, 0], pa[:, 1], c=pa[:, 2], cmap="viridis")
        for dx, dy, sec in pts:
            a.annotate(f"S{int(sec)}", (dx, dy), fontsize=7)
    a.axhline(0, color="gray", lw=0.5); a.axvline(0, color="gray", lw=0.5)
    off = cand.get("centroid_offset_arcsec")
    a.set(title=f"in-minus-out flux-weighted centroid per sector (mean {off if off is None else round(off, 2)}\")",
          xlabel="d column [arcsec]", ylabel="d row [arcsec]")
    a = ax[1, 1]
    if gaia:
        circ = plt.Circle((0, 0), 42, fill=False, color="gray", ls="--")
        a.add_patch(circ)
        for nb in gaia["neighbors"]:
            g = nb["g"] or 21
            a.scatter(nb["dra"], nb["ddec"], s=max(4, (21 - g) * 12), color="r" if nb.get("is_target") else "b", alpha=0.7)
            if not nb.get("is_target"):
                a.annotate(f"G={g:.1f}", (nb["dra"], nb["ddec"]), fontsize=7)
        a.set_xlim(-45, 45); a.set_ylim(-45, 45); a.set_aspect("equal")
        a.set(title=f"Gaia DR3 sources within 42\" ({len(gaia['neighbors'])}); red = target", xlabel="dRA [arcsec]", ylabel="dDec [arcsec]")
    else:
        a.text(0.5, 0.5, "Gaia query failed", ha="center")
    fig.tight_layout(); fig.savefig(path, dpi=90); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("batch", type=int); ap.add_argument("--no-gaia", action="store_true")
    a = ap.parse_args()
    b = a.batch
    out = os.path.join(here, "out", f"batch-{b}")
    deliv = os.path.join(here, "deliver", f"batch-{b}")
    os.makedirs(os.path.join(deliv, "vetting_plots"), exist_ok=True)
    for old_png in glob.glob(os.path.join(deliv, "vetting_plots", "*.png")):
        os.remove(old_png)  # plots of candidates from an earlier run must not linger
    manifest = list(csv.DictReader(open(os.path.join(here, f"batch-{b}.csv"))))
    teff = {r["tic_id"]: float(r["teff_k"]) for r in manifest}
    recs = {}
    for r in manifest:
        p = os.path.join(out, "targets", f"{r['tic_id']}.json")
        if os.path.exists(p):
            recs[r["tic_id"]] = json.load(open(p))
    # cross-target systematics: epochs of single events shared by several stars
    singles = [(tic, c["epoch_btjd"]) for tic, r in recs.items() for c in r["candidates"] if c["transit_type"] == "single"]
    rows, dropped = [], {"systematic_shared_epoch": 0, "near_periodic_transit": 0, "below_novel_single_snr": 0,
                         "periodic_failed_vetting": 0,
                         "noisy_target_many_single_dips": 0, "single_too_deep_for_planet": 0, "single_duration_at_grid_edge": 0, "periodic_too_deep_for_planet": 0,
                         "periodic_duration_too_long_for_star": 0, "periodic_repeat_or_alias_of_earlier_signal": 0}
    catp = _catalog_periods()
    for tic, r in recs.items():
        per = [c for c in r["candidates"] if c["transit_type"] == "periodic"]
        # count this star's independent single dips that survive the cross-target systematics test
        own = [c for c in r["candidates"] if c["transit_type"] == "single" and
               sum(1 for (o, e) in singles if o != tic and abs(e - c["epoch_btjd"]) < SYS_WINDOW_D) < SYS_MIN_TARGETS]
        r["n_single_raw"] = len(own)
        kept_single = 0
        kept_periods = []
        k = 0
        for c in r["candidates"]:
            if c["transit_type"] == "single":
                c["exofop_status"] = "not_listed" if c["exofop_status"] != "not_listed" else c["exofop_status"]  # a lone dip is not the catalogued periodic planet
                shared = sum(1 for (o, e) in singles if o != tic and abs(e - c["epoch_btjd"]) < SYS_WINDOW_D)
                if shared >= SYS_MIN_TARGETS:
                    dropped["systematic_shared_epoch"] += 1; continue
                if any(abs(((c["epoch_btjd"] - p["epoch_btjd"] + 0.5 * p["period_days"]) % p["period_days"]) - 0.5 * p["period_days"])
                       < 2 * p["duration_hours"] / 24 for p in per):
                    dropped["near_periodic_transit"] += 1; continue
                if c["exofop_status"] == "not_listed" and c["snr"] < NOVEL_SINGLE_SNR:
                    dropped["below_novel_single_snr"] += 1; continue
                if c["exofop_status"] == "not_listed" and r.get("n_single_raw", 0) > NOISY_TARGET_SINGLES:
                    dropped["noisy_target_many_single_dips"] += 1; continue
                if c["exofop_status"] == "not_listed" and c["depth_ppm"] > NOVEL_SINGLE_MAX_DEPTH_PPM:
                    dropped["single_too_deep_for_planet"] += 1; continue
                if c["exofop_status"] == "not_listed" and c["duration_hours"] >= max(PARAMS["single_durations_hours"]):
                    # best box at the grid edge: event is longer than ~9 h, which for an M dwarf (rho >~ 5 rho_sun)
                    # needs P >~ 5 yr; in FFI data these are scattered-light ramps, not transits
                    dropped["single_duration_at_grid_edge"] += 1; continue
                kept_single += 1
                if kept_single > 3:
                    continue
            else:
                if c["exofop_status"] != "not_listed" and not _matches_catalog(c["period_days"], catp.get(str(tic), [])):
                    c["exofop_status"] = "not_listed"  # extra signal on a known host: vet it like any new signal
                if c["exofop_status"] == "not_listed" and c["depth_ppm"] > NOVEL_SINGLE_MAX_DEPTH_PPM:
                    dropped["periodic_too_deep_for_planet"] += 1; continue
                if c["exofop_status"] == "not_listed":
                    from pipeline import teff_to_radius
                    rs = teff_to_radius(teff[tic]); rho = 1.0 / rs ** 2  # M ~ R for M dwarfs -> rho/rho_sun ~ R^-2
                    tmax_h = 13.0 * (c["period_days"] / 365.25) ** (1 / 3) * rho ** (-1 / 3)
                    if c["duration_hours"] > MAX_DURATION_FACTOR * tmax_h:
                        dropped["periodic_duration_too_long_for_star"] += 1; continue
                    prev = [q for q in kept_periods]
                    if any(abs(c["period_days"] / q * m - 1) < 0.02 for q in prev for m in (1, 2, 0.5, 3, 1 / 3)):
                        dropped["periodic_repeat_or_alias_of_earlier_signal"] += 1; continue
                kept_periods.append(c["period_days"])
                oe = c.get("odd_even_sigma")
                if c["exofop_status"] == "not_listed" and ((oe is not None and oe > 3) or c.get("n_transits", 0) < 3):
                    dropped["periodic_failed_vetting"] += 1; continue
            k += 1
            rows.append(dict(
                candidate_id=f"B{b}-TIC{tic}-{k:02d}", tic_id=str(tic), sectors_analyzed=r["sectors"],
                transit_type=c["transit_type"], epoch_btjd=round(c["epoch_btjd"], 5),
                period_days=None if c["period_days"] is None else round(c["period_days"], 6),
                duration_hours=round(c["duration_hours"], 3), depth_ppm=round(c["depth_ppm"], 1), snr=round(c["snr"], 2),
                est_radius_rearth=round(c["est_radius_rearth"], 2),
                odd_even_sigma=None if c.get("odd_even_sigma") is None else round(c["odd_even_sigma"], 2),
                centroid_offset_arcsec=None if c.get("centroid_offset_arcsec") is None else round(c["centroid_offset_arcsec"], 2),
                triceratops_fpp=None, triceratops_nfpp=None, exofop_status=c["exofop_status"],
                repro_command=f"git clone https://github.com/mmajjd926-netizen/tess-mdwarf-transit-scan && cd tess-mdwarf-transit-scan && pip install -r requirements.txt && python pipeline.py batch-{b}.csv out/batch-{b} --tic {tic} --workers 1 && python aggregate.py {b}",
            ))
    # vetting plots + gaia for not_listed
    tri_path = os.path.join(out, "triceratops.json")
    tri = json.load(open(tri_path)) if os.path.exists(tri_path) else {}
    gaia_all = {}
    for row in rows:
        if row["candidate_id"] in tri:
            row["triceratops_fpp"] = tri[row["candidate_id"]].get("fpp"); row["triceratops_nfpp"] = tri[row["candidate_id"]].get("nfpp")
        if row["exofop_status"] != "not_listed":
            continue
        g = None
        if not a.no_gaia:
            try:
                g = gaia_all.get(row["tic_id"]) or gaia_neighbors(row["tic_id"])
            except Exception as ex:
                print("gaia fail", row["tic_id"], ex)
        gaia_all[row["tic_id"]] = g
        c = dict(row); c["period_days"] = row["period_days"]
        plot(c, os.path.join(out, "lc", f"{row['tic_id']}.npz"), g, os.path.join(deliv, "vetting_plots", f"{row['candidate_id']}.png"))
    with open(os.path.join(deliv, "candidates.jsonl"), "w") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")
    json.dump(gaia_all, open(os.path.join(deliv, "gaia_neighbors.json"), "w"), indent=1)
    st = [r["status"] for r in recs.values()]
    summary = dict(
        batch=b, targets_in_manifest=len(manifest), targets_processed=len(recs),
        targets_with_data=st.count("ok"), targets_no_data=st.count("no_data"),
        targets_failed=len([s for s in st if s not in ("ok", "no_data")]),
        targets_not_run=len(manifest) - len(recs),
        sectors_stitched_total=int(sum(len(r["sectors"]) for r in recs.values() if r["status"] == "ok")),
        sectors_per_target_median=float(np.median([len(r["sectors"]) for r in recs.values() if r["status"] == "ok"] or [0])),
        products_used={k: sum(1 for r in recs.values() for v in r.get("products", {}).values() if v == k) for k in ("SPOC", "TESS-SPOC", "QLP")},
        runtime_s_total=round(sum(r.get("runtime_s", 0) for r in recs.values()), 1),
        candidates_reported=len(rows),
        candidates_by_status={s: sum(1 for r in rows if r["exofop_status"] == s) for s in ("not_listed", "known_toi", "known_ctoi")},
        dropped_in_vetting=dropped,
        failures={t: r.get("error", r["status"]) for t, r in recs.items() if r["status"] not in ("ok",)},
        method=dict(PARAMS, aggregate=dict(sys_window_days=SYS_WINDOW_D, sys_min_targets=SYS_MIN_TARGETS,
                                           novel_single_snr_min=NOVEL_SINGLE_SNR, noisy_target_max_single_dips=NOISY_TARGET_SINGLES,
                                           novel_single_max_depth_ppm=NOVEL_SINGLE_MAX_DEPTH_PPM,
                                           periodic_max_duration="<= 3 x 13h (P/365d)^(1/3) (rho*/rho_sun)^(-1/3), rho* ~ R*^-2",
                                           periodic_alias_rule="drop later signals within 2% of 1x/2x/0.5x/3x/(1/3)x an earlier period",
                                           novel_periodic_requires=">=3 transits with data and odd/even < 3 sigma",
                                           exofop_tables="ExoFOP TOI + CTOI CSV downloaded 2026-11-30",
                                           gaia="Gaia DR3 cone 42 arcsec (astroquery)",
                                           radius="Rp = sqrt(depth) * R* (Mann-like Teff-R relation)")),
    )
    json.dump(summary, open(os.path.join(deliv, "scan_summary.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k not in ("method", "failures")}, indent=1))


if __name__ == "__main__":
    main()

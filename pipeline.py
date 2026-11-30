#!/usr/bin/env python
"""TESS M-dwarf transit search: fetch -> stitch -> detrend -> BLS (periodic) + box scan (single/duo)
-> vet (odd/even, shape, centroid, ExoFOP) -> candidates.jsonl + scan_summary.json.

Usage:
  python pipeline.py batch-1.csv out/batch-1 [--tic 389900760] [--workers 2]

All data comes from public MAST light curves (SPOC 120 s > TESS-SPOC FFI > QLP), via lightkurve.
"""
import argparse, csv, json, os, shutil, sys, time, traceback, warnings
import numpy as np

warnings.filterwarnings("ignore")

PRIORITY = {"SPOC": 0, "TESS-SPOC": 1, "QLP": 2, "TARS": 3}
PARAMS = dict(
    products_priority=["SPOC(120s)", "TESS-SPOC", "QLP", "TARS (read directly: TIME/FLUX only)"],
    quality_bitmask="default",
    bin_minutes=10.0,
    detrend=dict(method="biweight", window_length_days=1.0, edge_cutoff_days=0.25, break_tolerance_days=0.5),
    flare_clip_sigma_upper=3.0,
    max_sector_mad=0.05,
    min_valid_flux=0.6,  # >40% dips: bad cadences (no planet transit is that deep on an M dwarf)
    season_gap_days=60.0,
    bls_period_min_days=0.5,
    bls_period_max_days=30.0,
    bls_durations_hours=[0.75, 1.0, 1.5, 2.0, 3.0, 4.5, 6.0],
    bls_oversample=2,
    full_baseline_bls_max_points=30000,
    periodic_snr_min=7.0,
    periodic_sde_min=8.0,
    strong_snr=15.0,      # very high-SNR signals in 1-3 sectors (few transits) have intrinsically low SDE
    strong_sde_min=6.0,
    short_baseline_snr=10.0,
    short_baseline_sde_min=5.0,
    single_durations_hours=[1.0, 2.0, 3.0, 4.5, 6.0, 9.0],
    single_snr_min=7.0,
    single_edge_exclusion_days=0.3,
    single_min_coverage=0.7,
    max_planets_per_target=3,
)
PIX_ARCSEC = 21.0
R_SUN_EARTH = 109.1


def teff_to_radius(teff):
    # Mann et al. (2015)-style M-dwarf Teff-R relation (approximate polynomial)
    x = teff / 3500.0
    r = 10.5440 - 33.7546 * x + 35.1909 * x ** 2 - 11.5928 * x ** 3
    return float(np.clip(r, 0.1, 0.7))


def fetch(tic, cache):
    import lightkurve as lk
    res = lk.search_lightcurve(f"TIC {tic}")
    if len(res) == 0:
        return [], {}
    tab = res.table
    best = {}
    for i in range(len(tab)):
        a = str(tab["author"][i])
        if a not in PRIORITY:
            continue
        exp = float(tab["exptime"][i])
        if a == "SPOC" and exp < 100:  # skip 20 s
            continue
        sec = int(str(tab["mission"][i]).split()[-1])
        key = (PRIORITY[a], exp)
        if sec not in best or key < best[sec][0]:
            best[sec] = (key, i, a)
    segs = []
    used = {}
    for sec in sorted(best):
        _, i, a = best[sec]
        if a == "TARS":
            seg = read_tars(res, i, cache)
            if seg is not None:
                seg["sector"] = sec; segs.append(seg); used[sec] = a
            continue
        try:
            lc = res[i].download(download_dir=cache, quality_bitmask="default")
        except Exception:
            continue
        if lc is None:
            continue
        t = np.asarray(lc.time.value, float)
        f = np.asarray(lc.flux.value, float)
        e = np.asarray(lc.flux_err.value, float) if lc.flux_err is not None else np.full_like(f, np.nan)
        c1 = c2 = None
        for n1, n2 in (("mom_centr1", "mom_centr2"), ("centroid_col", "centroid_row")):
            if n1 in lc.colnames and n2 in lc.colnames:
                c1 = np.asarray(lc[n1].value, float); c2 = np.asarray(lc[n2].value, float); break
        if c1 is None:
            c1 = np.full_like(f, np.nan); c2 = np.full_like(f, np.nan)
        m = np.isfinite(t) & np.isfinite(f)
        if m.sum() < 100:
            continue
        t, f, e, c1, c2 = t[m], f[m], e[m], c1[m], c2[m]
        med = np.nanmedian(f)
        f = f / med; e = e / med
        if not np.all(np.isfinite(e)):
            e = np.full_like(f, np.nanstd(np.diff(f)) / np.sqrt(2))
        segs.append(dict(sector=sec, author=a, t=t, f=f, e=e, c1=c1, c2=c2))
        used[sec] = a
    return segs, used


def read_tars(res, i, cache):
    """TARS HLSP files hold only TIME/FLUX; lightkurve cannot parse them, so fetch the FITS directly."""
    import urllib.request
    from astropy.io import fits
    uri = str(res.table["dataURI"][i]) if "dataURI" in res.table.colnames else None
    if not uri:
        return None
    path = os.path.join(cache, os.path.basename(uri))
    try:
        urllib.request.urlretrieve("https://mast.stsci.edu/api/v0.1/Download/file?uri=" + uri, path)
        with fits.open(path) as h:
            t = np.asarray(h[1].data["TIME"], float); f = np.asarray(h[1].data["FLUX"], float)
    except Exception:
        return None
    m = np.isfinite(t) & np.isfinite(f) & (f > 0)
    if m.sum() < 100:
        return None
    t, f = t[m], f[m] / np.nanmedian(f[m])
    e = np.full_like(f, 1.4826 * np.nanmedian(np.abs(np.diff(f))) / np.sqrt(2))
    nan = np.full_like(f, np.nan)
    return dict(author="TARS", t=t, f=f, e=e, c1=nan, c2=nan.copy())


def binlc(t, f, e, c1, c2, dt):
    if len(t) < 2 or np.nanmedian(np.diff(t)) >= dt * 0.9:
        return t, f, e, c1, c2
    idx = np.floor((t - t[0]) / dt).astype(int)
    u, inv, cnt = np.unique(idx, return_inverse=True, return_counts=True)
    def m(x):
        s = np.bincount(inv, weights=np.nan_to_num(x)); return s / cnt
    tb = m(t); fb = m(f); c1b = m(c1); c2b = m(c2)
    eb = np.sqrt(np.bincount(inv, weights=np.nan_to_num(e) ** 2)) / cnt
    keep = cnt >= max(2, int(0.5 * cnt.max()))
    return tb[keep], fb[keep], eb[keep], c1b[keep], c2b[keep]


def prepare(segs):
    from wotan import flatten
    d = PARAMS["detrend"]
    T, F, E, C1, C2, S = [], [], [], [], [], []
    for s in segs:
        t, f, e, c1, c2 = binlc(s["t"], s["f"], s["e"], s["c1"], s["c2"], PARAMS["bin_minutes"] / 1440.0)
        fl = flatten(t, f, method=d["method"], window_length=d["window_length_days"],
                     edge_cutoff=d["edge_cutoff_days"], break_tolerance=d["break_tolerance_days"])
        ok = np.isfinite(fl)
        t, fl, e, c1, c2 = t[ok], fl[ok], e[ok], c1[ok], c2[ok]
        mad = 1.4826 * np.nanmedian(np.abs(fl - np.nanmedian(fl)))
        if not np.isfinite(mad) or mad > PARAMS["max_sector_mad"]:
            continue  # sector too noisy to hold any planetary transit (bad FFI extraction / blended aperture)
        ok = (fl < 1 + PARAMS["flare_clip_sigma_upper"] * mad) & (fl > PARAMS["min_valid_flux"])
        T.append(t[ok]); F.append(fl[ok]); E.append(np.full(ok.sum(), mad)); C1.append(c1[ok]); C2.append(c2[ok])
        S.append(np.full(ok.sum(), s["sector"]))
    if not T:
        return None
    o = np.argsort(np.concatenate(T))
    cat = lambda L: np.concatenate(L)[o]
    return dict(t=cat(T), f=cat(F), e=cat(E), c1=cat(C1), c2=cat(C2), s=cat(S))


def _bls_grid(tt, ff, ee, pmin, pmax, durs, span):
    from astropy.timeseries import BoxLeastSquares
    # spacing so that accumulated phase drift over the season stays < duration / oversample
    periods = [pmin]
    while periods[-1] < pmax:
        p = periods[-1]
        dur = max(durs.min(), 0.04 * p ** (1 / 3.0))
        periods.append(p + p * dur / (PARAMS["bls_oversample"] * span))
    bls = BoxLeastSquares(tt, ff, ee)
    return bls.power(np.array(periods), durs[durs < pmin * 0.5], objective="snr", oversample=4)


def bls_search(t, f, e, mask):
    """Periodic search run per observing season (gap > season_gap_days) so the period grid stays
    tractable for multi-year CVZ baselines; the best season peak is then refined on the full stitched
    light curve with a fine local grid (which folds in every other season's transits)."""
    from astropy.timeseries import BoxLeastSquares
    tt, ff, ee = t[~mask], f[~mask], e[~mask]
    if len(tt) < 200:
        return None
    durs = np.array(PARAMS["bls_durations_hours"]) / 24.0
    pmin = PARAMS["bls_period_min_days"]
    cuts = np.where(np.diff(tt) > PARAMS["season_gap_days"])[0]
    bounds = np.r_[0, cuts + 1, len(tt)]
    best = None
    for a, b in zip(bounds[:-1], bounds[1:]):
        if b - a < 200:
            continue
        span = tt[b - 1] - tt[a]
        pmax = min(PARAMS["bls_period_max_days"], span / 2.0)
        if pmax <= pmin:
            continue
        r = _bls_grid(tt[a:b], ff[a:b], ee[a:b], pmin, pmax, durs, span)
        pw = r.power
        sde = (pw.max() - np.median(pw)) / (np.std(pw) + 1e-12)
        k = int(np.argmax(pw))
        if best is None or sde > best["sde"]:
            best = dict(P=float(r.period[k]), dur=float(r.duration[k]), sde=float(sde))
    if len(bounds) > 2 and len(tt) <= PARAMS["full_baseline_bls_max_points"]:
        # sparse multi-season coverage (e.g. 5 scattered sectors): each season alone holds too few
        # transits, so also search the whole stitched baseline at once and keep the stronger peak
        span = tt.max() - tt.min()
        r = _bls_grid(tt, ff, ee, pmin, PARAMS["bls_period_max_days"], durs, span)
        pw = r.power
        sde = (pw.max() - np.median(pw)) / (np.std(pw) + 1e-12)
        k = int(np.argmax(pw))
        if best is None or sde > best["sde"]:
            best = dict(P=float(r.period[k]), dur=float(r.duration[k]), sde=float(sde))
    if best is None:
        return None
    span = tt.max() - tt.min()
    P0, d0 = best["P"], best["dur"]
    width = P0 * 3 * d0 / max(1.0, min(span, 400.0))
    periods = np.linspace(P0 - width, P0 + width, 2001)
    dgrid = np.unique(np.clip(np.array([0.7, 0.85, 1.0, 1.2, 1.4]) * d0, 0.02, P0 * 0.3))
    r = BoxLeastSquares(tt, ff, ee).power(periods, dgrid, objective="snr", oversample=10)
    k = int(np.argmax(r.power))
    return dict(P=float(r.period[k]), t0=float(r.transit_time[k]), dur=float(r.duration[k]), depth=float(r.depth[k]),
                sde=best["sde"])


def box_snr(t, f, sigma, center, dur):
    m = np.abs(t - center) < dur / 2
    n = m.sum()
    if n == 0:
        return 0, 0, 0
    dep = 1 - np.mean(f[m])
    return dep / sigma * np.sqrt(n), dep, n


def single_scan(D, mask, cadence):
    """Box scan for isolated dips. Residuals are whitened per sector (robust MAD), the box SNR series of
    each trial duration is divided by its own robust scatter (absorbs red noise), and a dip must be carried
    by most in-box points (median depth >= 0.5 x mean depth), sit away from gaps, and be <= 30 % deep."""
    t, f, s = D["t"][~mask], D["f"][~mask], D["s"][~mask]
    if len(t) < 100:
        return []
    z = np.empty_like(f)
    for sec in np.unique(s):
        m = s == sec
        mad = 1.4826 * np.median(np.abs(f[m] - np.median(f[m])))
        z[m] = (1 - f[m]) / max(mad, 1e-6)
    gaps = np.where(np.diff(t) > 0.2)[0]
    seg_lo = np.r_[t[0], t[gaps + 1]]; seg_hi = np.r_[t[gaps], t[-1]]
    cs = np.r_[0, np.cumsum(z)]
    events = []
    for dh in PARAMS["single_durations_hours"]:
        dur = dh / 24.0
        centers = np.arange(t[0], t[-1], dur / 3)
        lo = np.searchsorted(t, centers - dur / 2); hi = np.searchsorted(t, centers + dur / 2)
        n = hi - lo
        ok = (n >= PARAMS["single_min_coverage"] * dur / cadence) & (n >= 3)
        if ok.sum() < 50:
            continue
        snr = np.where(ok, (cs[hi] - cs[lo]) / np.sqrt(np.maximum(n, 1)), 0)
        red = 1.4826 * np.median(np.abs(snr[ok] - np.median(snr[ok])))
        snr = snr / max(red, 1.0)
        sel = np.where(ok & (snr >= PARAMS["single_snr_min"]))[0]
        for k in sel:
            c = centers[k]
            j = np.searchsorted(seg_hi, c)
            if j >= len(seg_lo):
                continue
            if c - seg_lo[j] < PARAMS["single_edge_exclusion_days"] or seg_hi[j] - c < PARAMS["single_edge_exclusion_days"]:
                continue
            fin = f[lo[k]:hi[k]]
            dmean = 1 - fin.mean(); dmed = 1 - np.median(fin)
            if dmean <= 0 or dmed < 0.5 * dmean or dmean > 0.3:
                continue
            events.append((float(snr[k]), float(c), dur, float(dmean), int(n[k])))
    events.sort(reverse=True)
    out = []
    for ev in events:  # keep strongest per 1.5 day window
        if all(abs(ev[1] - o[1]) > 1.5 for o in out):
            out.append(ev)
    return out[:10]


def shape_and_oddeven(t, f, P, t0, dur):
    ph = ((t - t0 + 0.5 * P) % P) - 0.5 * P
    intr = np.abs(ph) < dur / 2
    epoch = np.round((t - t0) / P).astype(int)
    odd = intr & (epoch % 2 == 1); even = intr & (epoch % 2 == 0)
    sig = 1.4826 * np.median(np.abs(f[~intr] - np.median(f[~intr])))
    def dd(m):
        if m.sum() < 2:
            return np.nan, np.nan
        return 1 - np.mean(f[m]), sig / np.sqrt(m.sum())
    do, eo = dd(odd); de, ee = dd(even)
    oe = abs(do - de) / np.hypot(eo, ee) if np.isfinite(do) and np.isfinite(de) else None
    # U vs V: compare depth in central third vs outer two thirds of the transit
    core = np.abs(ph) < dur / 6; wing = intr & ~core
    ratio = None
    if core.sum() > 2 and wing.sum() > 2:
        dc = 1 - np.mean(f[core]); dw = 1 - np.mean(f[wing])
        ratio = float(dw / dc) if dc > 0 else None  # ~1 => U (flat), ~0.5 or lower => V
    return (None if oe is None else float(oe)), ratio


def centroid_offset(D, intr):
    c1, c2 = D["c1"], D["c2"]
    offs = []
    for s in np.unique(D["s"][intr]):
        ms = D["s"] == s
        a = ms & intr; b = ms & ~intr
        if a.sum() < 2 or b.sum() < 20 or not np.isfinite(c1[a]).any():
            continue
        dx = np.nanmean(c1[a]) - np.nanmedian(c1[b]); dy = np.nanmean(c2[a]) - np.nanmedian(c2[b])
        offs.append((dx, dy, a.sum()))
    if not offs:
        return None
    w = np.array([o[2] for o in offs], float)
    dx = np.sum([o[0] * o[2] for o in offs]) / w.sum(); dy = np.sum([o[1] * o[2] for o in offs]) / w.sum()
    return float(np.hypot(dx, dy) * PIX_ARCSEC)


def exofop_status(tic, here):
    st = "not_listed"
    for name, key in (("toi.csv", "known_toi"), ("ctoi.csv", "known_ctoi")):
        p = os.path.join(here, name)
        if os.path.exists(p):
            with open(p) as fh:
                for r in csv.DictReader(fh):
                    if r.get("TIC ID") == str(tic):
                        return key
    return st


def analyse(tic, teff, outdir, here):
    cache = os.path.join(outdir, "cache", str(tic))
    os.makedirs(cache, exist_ok=True)
    t_start = time.time()
    rec = dict(tic_id=str(tic), status="ok", sectors=[], candidates=[])
    try:
        segs, used = fetch(tic, cache)
        rec["sectors"] = sorted(used)
        rec["products"] = {str(k): v for k, v in used.items()}
        if not segs:
            rec["status"] = "no_data"; return rec
        D = prepare(segs)
        if D is None or len(D["t"]) < 200:
            rec["status"] = "too_few_points"; return rec
        t, f, e = D["t"], D["f"], D["e"]
        cadence = np.median(np.diff(t))
        rstar = teff_to_radius(teff)
        mask = np.zeros(len(t), bool)
        status = exofop_status(tic, here)
        for k in range(PARAMS["max_planets_per_target"]):
            r = bls_search(t, f, e, mask)
            if r is None:
                break
            P, t0, dur, depth = r["P"], r["t0"], r["dur"], r["depth"]
            ph = ((t - t0 + 0.5 * P) % P) - 0.5 * P
            intr = (np.abs(ph) < dur / 2) & ~mask
            sig = 1.4826 * np.median(np.abs(f[~mask & ~intr] - 1))
            snr = depth / sig * np.sqrt(max(intr.sum(), 1))
            ntr = len(np.unique(np.round((t[intr] - t0) / P)))
            sde_ok = (r["sde"] >= PARAMS["periodic_sde_min"]
                      or (snr >= PARAMS["strong_snr"] and r["sde"] >= PARAMS["strong_sde_min"])
                      # 1-3 sectors: few transits per signal, so the SDE of a real planet is intrinsically low
                      or (len(rec["sectors"]) <= 3 and snr >= PARAMS["short_baseline_snr"] and r["sde"] >= PARAMS["short_baseline_sde_min"]))
            if snr < PARAMS["periodic_snr_min"] or not sde_ok or ntr < 2 or depth <= 0:
                break
            oe, shape = shape_and_oddeven(t[~mask], f[~mask], P, t0, dur)
            cen = centroid_offset(D, intr)
            rec["candidates"].append(dict(transit_type="periodic", epoch_btjd=t0, period_days=P, duration_hours=dur * 24,
                                          depth_ppm=depth * 1e6, snr=float(snr), sde=r["sde"], n_transits=int(ntr),
                                          est_radius_rearth=float(np.sqrt(max(depth, 0)) * rstar * R_SUN_EARTH),
                                          odd_even_sigma=oe, uv_ratio=shape, centroid_offset_arcsec=cen,
                                          exofop_status=status))
            mask |= np.abs(ph) < dur  # mask 2x duration and iterate
        sev = single_scan(D, mask, cadence)
        rec["n_single_raw"] = len(sev)
        for s_, c, dur, dep, n in sev:  # all (<= 10); aggregate.py removes shared-epoch systematics, keeps top 3
            intr = np.abs(t - c) < dur / 2
            rec["candidates"].append(dict(transit_type="single", epoch_btjd=c, period_days=None, duration_hours=dur * 24,
                                          depth_ppm=dep * 1e6, snr=s_, n_points=n,
                                          est_radius_rearth=float(np.sqrt(max(dep, 0)) * rstar * R_SUN_EARTH),
                                          odd_even_sigma=None, uv_ratio=None, centroid_offset_arcsec=centroid_offset(D, intr),
                                          exofop_status=status))
        rec["n_points"] = int(len(t)); rec["rms_ppm"] = float(1.4826 * np.median(np.abs(f - 1)) * 1e6)
        np.savez_compressed(os.path.join(outdir, "lc", f"{tic}.npz"), t=t, f=f, c1=D["c1"], c2=D["c2"], s=D["s"])
    except Exception as ex:
        rec["status"] = "error"; rec["error"] = repr(ex)[:300]; rec["trace"] = traceback.format_exc()[-800:]
    finally:
        rec["runtime_s"] = round(time.time() - t_start, 1)
        shutil.rmtree(cache, ignore_errors=True)
    return rec


def worker(args):
    tic, teff, outdir, here = args
    p = os.path.join(outdir, "targets", f"{tic}.json")
    if os.path.exists(p):
        return json.load(open(p))
    rec = analyse(tic, teff, outdir, here)
    json.dump(rec, open(p, "w"))
    print(tic, rec["status"], len(rec["sectors"]), "sectors", len(rec["candidates"]), "cands", rec["runtime_s"], "s", flush=True)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("manifest"); ap.add_argument("outdir")
    ap.add_argument("--tic"); ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    here = os.path.dirname(os.path.abspath(__file__))
    for sub in ("targets", "lc", "cache"):
        os.makedirs(os.path.join(a.outdir, sub), exist_ok=True)
    rows = list(csv.DictReader(open(a.manifest)))
    if a.tic:
        rows = [r for r in rows if r["tic_id"] == a.tic]
    jobs = [(r["tic_id"], float(r["teff_k"]), a.outdir, here) for r in rows]
    if a.workers > 1:
        from multiprocessing import Pool
        with Pool(a.workers) as pool:
            list(pool.imap_unordered(worker, jobs))
    else:
        for j in jobs:
            worker(j)


if __name__ == "__main__":
    main()

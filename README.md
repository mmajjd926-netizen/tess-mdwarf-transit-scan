# TESS M-dwarf transit scan

Reproducible search for periodic, duo- and single-transit signals in faint (Tmag 13.5-15.5) M dwarfs, using only
public TESS light curves from MAST.

## Pipeline (`pipeline.py`)
1. **Fetch & stitch**: per sector, the best available public light curve is used:
   SPOC 120 s PDCSAP > TESS-SPOC FFI PDCSAP > QLP > TARS (FFI, read directly: TIME/FLUX only). Default quality mask,
   each sector normalised by its median.
2. **Bin & detrend**: 10-min bins; `wotan` biweight, 1.0 d window (keeps 1-6 h transits), 0.25 d edge cut, breaks at
   gaps > 0.5 d; flares clipped at +3 sigma.
3. **Periodic search**: astropy BLS (objective = SNR), 0.5-30 d, durations 0.75-6 h. For multi-year CVZ baselines the
   grid is run per observing season (gaps > 60 d) and the best peak is refined on the full stitched light curve.
   Accept SNR >= 7 and SDE >= 8 with >= 2 transits; mask and iterate (up to 3 signals).
4. **Single / duo transits**: box scan (1-9 h) on per-sector whitened residuals; each duration's SNR series is
   divided by its own robust scatter (red noise). SNR >= 7, away from gaps, depth carried by the in-box median.
5. **Vetting** (`aggregate.py`, `tri.py`): ExoFOP TOI/CTOI cross-match, odd/even depth difference, U/V shape ratio,
   in- vs out-of-transit flux-weighted centroid offset per sector, Gaia DR3 neighbours within 42", cross-target
   systematics (dips at the same epoch in >= 2 other stars), TRICERATOPS FPP/NFPP.

## Reproduce
```
python -m venv venv && venv/bin/pip install -r requirements.txt   # triceratops: pip install --no-deps triceratops
python pipeline.py batch-1.csv out/batch-1 --workers 3   # or --tic <TIC> for one star
python aggregate.py 1          # -> deliver/batch-1/{candidates.jsonl,scan_summary.json,vetting_plots/}
python tri.py 1 && python aggregate.py 1                 # TRICERATOPS FPP/NFPP merged into candidates
```
ExoFOP tables used for cross-matching: `toi.csv` / `ctoi.csv` from exofop.ipac.caltech.edu (download_toi.php,
download_ctoi.php).

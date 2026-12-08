# Reproducing Figure 5

The qualified Linux environment uses Python 3.7.12, NumPy 1.21.5, matplotlib 3.5.3 and Pillow (version pinned in requirements.txt). The entrypoint requires only these libraries and selects numerical and plotting functions from the preserved source files without executing their original setup. Raw-signal preprocessing is outside this compact workflow.

For a separate environment, install requirements.txt using Python 3.7.12. The pinned dependencies installed successfully into a new isolated Python 3.7.12 virtual environment, and a clean checkout passed all 1,506 numerical comparisons there. Its PNG did not match pixel-exactly. The PyPI Matplotlib 3.5.3 wheel used bundled FreeType 2.6.1, whereas the qualified Conda build uses system FreeType 2.12.1. The font files were unchanged. Pixel-exact reproduction therefore requires the qualified rendering build, not only matching package version numbers.

```sh
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
python scripts/reproduce.py --output /path/to/new/results
python -m unittest discover -s tests -v
```

An absolute path to scripts/reproduce.py works from an unrelated working directory. Set MPLCONFIGDIR to a writable cache directory if needed. No internal server path or other checkout is required.

## What is recomputed

All fourteen 15-by-contact energy maps are loaded from hash-authenticated compact inputs. Their means are independently checked against the individual trial energies. Original functions compute all-contact BBN–tone and BBN–mean-tone correlations, response strengths, contact masks, margins and clear-response classifications. The original raw-code order and RandomState(20261024) stream are preserved for 2,000 within-code/BBN trial-bootstrap draws per tone, followed by label permutation. All 392 per-tone CI endpoints are recomputed.

DiSc magnitude uses the largest sixteen signed contact means per tone; its SEM conditions on those fixed contacts. UPROBE uses the first strongest contiguous ten-contact region selected from signed mean-tone energy; negative contact means contribute zero to the magnitude. Its SEM uses fixed weights for positive contact means divided by ten. Individual trial values are not clipped. Both uncertainties are conditional on the selected contacts; selection uncertainty is not included.

A clear maximum satisfies `(best-second)/abs(best) >= 0.20` with positive best value. Spatial correlations always use all 64 DiSc or 23 UPROBE contacts.

Group uncertainty uses 10,000 penetration-bootstrap draws, default_rng(0), percentile 95% CI. Exact two-sided sign-flip tests enumerate every sign pattern of Fisher-z correlations clipped to ±0.999999, with a 1e-12 comparison guard. These tests evaluate correlations against zero separately within each probe group, not a difference between DiSc and UPROBE. Group units are penetrations; they are not established independent animals.

## Validation boundaries

Reference inputs are read after estimates are computed. The final panel arrays, per-tone strength/SEM/CI values, trial counts, masks, classifications and group summaries must agree. Numerical comparison tolerances are energy/strength/SEM absolute 1e-10; correlations and CI endpoints absolute 1e-12; counts, masks and classifications exact. Floating-point residuals are reported rather than described as bitwise equality.

The authoritative figure is `figures/Figure5.png` / `figures/Figure5.pdf`. PNG dimensions, pixel equality and text-boundary checks are reported separately. PDF metadata can differ between renders. The qualified Matplotlib 3.5.3/FreeType 2.12.1 build and Liberation Sans fonts reproduce the PNG exactly; numerical success alone does not imply pixel equality.

Raw-signal preprocessing is documented but not rerun from compact features. The original unpublished summary archives are unavailable; numerical comparisons use the preserved final source-derived reference tables.

## Reading the two validation outcomes

In the analysis script, top-level `validation.json` → `pass` records successful numerical/analysis checks and completion of rendering/text QA. It does **not** require pixel equality. Read `rendering.png_pixel_exact` separately, together with `rendering.matplotlib`, `png_same_dimensions` and `png_max_channel_difference`. The qualified build uses Matplotlib 3.5.3 with system FreeType 2.12.1 and the recorded fonts. If an unqualified build produces a different image while numerical checks pass, report **numerical PASS; rendering MISMATCH (unqualified environment)**, retaining the version and measured pixel difference. If the image comparison was not executed, report rendering **NOT ASSESSED**. Never replace the frozen reference image or relax numerical criteria to hide a rendering difference.

Complete raw NHP recordings are not included; this workflow starts from the processed trial-level inputs described in docs/DATA.md.

The qualified rendering build and font hashes are recorded in [environment/rendering.json](environment/rendering.json). To require the pixel gate in addition to the numerical tests, run `JNE_REQUIRE_PIXEL_EXACT=1 python -m unittest discover -s tests -v` in that environment. The ordinary suite tests numerical agreement with the reference results; the rendering result is always reported separately.

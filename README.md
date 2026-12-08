# Experimental DiSc and UPROBE recordings

This repository provides the final processed trial features, analysis code and Figure 5 for *Biophysical modeling reveals how recording geometry shapes representations of cortical activity.* Journal of Neural Engineering, manuscript JNE-111666, provisionally accepted for publication.

## Recordings and data

Fourteen penetrations comprise six DiSc recordings with 64 analyzed contacts each and eight UPROBE recordings with 23 contacts each. All 17,654 retained trials are included. [data/processed](data/processed/) contains one final feature file per recording; [recording identities and schema](docs/DATA.md) describe trial energies, baseline/response measurements, raw and acoustic stimulus codes, timing and contact indices. These compact features are sufficient for Figure 5 and its uncertainty estimates; they are not complete raw recordings.

## Reproduce Figure 5

Use Python 3.7.12 with the pinned NumPy 1.21.5, Matplotlib 3.5.3 and Pillow 9.4.0 dependencies:

```sh
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
python scripts/reproduce.py --output /path/to/new/results
python -m unittest discover -s tests -v
```

The output includes numerical tables, contact masks, uncertainty, validation results and `figures/Figure5.png` / `figures/Figure5.pdf`. The authoritative figure is [Figure5.png](figures/Figure5.png) ([PDF](figures/Figure5.pdf)); final reference values are in [data/reference](data/reference/). The pipeline performs 1,506 numerical comparisons. Pixel equality is checked separately against the reference PNG in the [qualified rendering environment](environment/rendering.json). A fresh PyPI installation passed the numerical checks but differed in pixels; Matplotlib version alone does not establish rendering identity. See [reproduction details](REPRODUCIBILITY.md).

## Expected results

| Probe | Penetrations | Mean spatial r | 95% bootstrap CI | Exact two-sided p | Clear maxima |
|---|---:|---:|---|---:|---:|
| DiSc | 6 | 0.802201 | [0.739651, 0.857810] | 0.03125 | 2/6 |
| UPROBE | 8 | 0.874893 | [0.765694, 0.963257] | 0.0078125 | 5/8 |

The exact two-sided sign-flip p-values test correlations against zero separately within each probe group; they do not test a DiSc–UPROBE difference.

Spatial correlations use all analyzed contacts. Tone-response magnitudes use sixteen selected DiSc contacts per tone or one contiguous ten-contact UPROBE region per penetration. A clear maximum requires `(best-second)/abs(best) >= 0.20` and a positive best response. [Methods](REPRODUCIBILITY.md) explain selection, bootstrap ordering and conditional uncertainty.

## Acquisition and scientific scope

The physical DiSc contained 128 available contacts; 64 were wired and recorded and 64 were unwired. The 8×8 analysis representation does not authenticate the physical wiring map or spacing. UTH separately simulates 128 contacts. DiSc amplitude calibration and physical cortical registration remain unverified; cross-probe amplitudes are not directly calibrated for comparison.

[Stimulus identity and timing](docs/TIMING.md) documents the acoustic sequence, acquisition-code mapping and final onset rules. sd27005 uses event-specific MUA TTL onsets; the other seven UPROBE recordings retain their validated EV2-minus-one analysis onsets. Group units are penetrations, not established independent animals. Uncertainty in selected-contact magnitudes is conditional on the selected contacts. Fixed stimulus order confounds frequency with stimulus history.

## Related repositories

- [A1 model, reference simulations and Figures 2–3](https://github.com/NathanKlineInstitute/A1-DiSc-JNE)
- [UTH device simulations, Figure 4 and S9](https://github.com/TBBL-UTHealth/NetPyNE-DiSc-A1)
- [ModelDB accession 2041703](https://modeldb.science/2041703)
- [Published 2023 Cell Reports model](https://github.com/NathanKlineInstitute/Macaque_auditory_thalamocortical_model_data) and its [ModelDB entry](https://modeldb.science/2014832)

## Citation and license

See [citation](CITATION.md) and the [MIT license](LICENSE) with its [scope and third-party notices](LICENSE_INFORMATION.md).

## Contributors

Yoshinao Kajikawa (NKI) collected the nonhuman primate electrophysiological data. Alan Diaz-Montiel (NKI) developed the experimental data analysis and visualizations in collaboration with Amada Abrego and Jace Willis at UTH. See [provenance](PROVENANCE.md) and [citation](CITATION.md).

# Scientific scope

Figure 5 uses six DiSc and eight UPROBE penetrations, comprising 17,654 retained trials. Spatial correlations use all analyzed contacts; response magnitudes use selected contacts. Clear maxima are 2/6 and 5/8, defined by a positive best response and `(best-second)/abs(best) >= 0.20`.

Acquisition-confirmed stimulus identities and the onset rules in [TIMING.md](docs/TIMING.md) define the analysis. sd27005 uses event-specific MUA TTL onsets; the other seven UPROBE recordings use EV2-minus-one onsets. Trial uncertainty for response magnitudes is conditional on selected contacts. Group units are penetrations, not established independent animals. The exact sign-flip p-values test correlations against zero within each probe group; they do not establish a difference between probe groups.

The physical DiSc has 128 available contacts, with 64 wired and recorded and 64 unwired. An 8×8 analysis array does not specify the physical wiring map. UTH separately simulates 128 contacts. Physical registration, acoustic delay and cross-probe amplitude calibration remain unverified, and fixed stimulus order confounds frequency with stimulus history.

The original unpublished summary archives are unavailable. The included final reference tables and trial features support numerical reproduction, but do not establish byte identity with those unavailable archives. Complete raw recordings are not included. See [reproducibility](REPRODUCIBILITY.md) for numerical and rendering criteria.

The final supplement presents DiSc frequency maps and direction profiles in S5, UPROBE frequency-response profiles in S6 and corrected UPROBE frequency correlations in S7. The S7 curves and frequency-order statistics use the corrected acoustic order throughout. Acquisition codes remain available in the processed files to reproduce the mapping.

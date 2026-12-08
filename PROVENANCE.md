# Experimental data and analysis

The dataset contains six DiSc and eight UPROBE penetrations, comprising 17,654 retained trials. [Recording metadata](data/sessions.json) identifies the source recordings, analyzed contacts, units, sampling rate and analysis windows. Each recording has one processed feature file under [data/processed](data/processed/), containing trial energies, baseline and response measurements, stimulus codes, onset times and mean waveform summaries. These features support Figure 5; complete raw electrophysiology recordings are not included.

Acquisition codes and acoustic stimulus identities are stored separately. [Timing methods](docs/TIMING.md) describe the stimulus sequence and onset definitions, including event-specific MUA TTL onsets for sd27005 and EV2-minus-one onsets for the other seven UPROBE recordings. [Data documentation](docs/DATA.md) describes preprocessing, channel indexing and the distinction between physical contacts and recorded channels.

The analysis computes all-contact spatial correlations and selected-contact response magnitudes, with trial-bootstrap intervals, conditional SEM and penetration-level group statistics. Exact sign-flip tests evaluate correlations against zero separately within each probe group; they do not compare DiSc with UPROBE. [Reproducibility](REPRODUCIBILITY.md) specifies the estimators, random seeds and numerical tolerances. Source functions and notices are included in `scripts/original/`; [file](data/INPUT_MANIFEST.json) and [array](data/FIELD_IDENTITIES.json) checksums identify the inputs.

## Contributors

Yoshinao Kajikawa (NKI) collected the nonhuman primate electrophysiological data. Alan Diaz-Montiel (NKI) developed the experimental data analysis and visualizations in collaboration with Amada Abrego and Jace Willis at UTH. See [citation](CITATION.md).

# Processed trial features

| ID | Recording | Probe | Analyzed contacts | Retained trials |
|---|---|---|---:|---:|
| D1 | cr19_251103_134626 | DiSc | 64 | 1909 |
| D2 | cr23_251112_122643 | DiSc | 64 | 1515 |
| D3 | cr25_251117_114700 | DiSc | 64 | 1470 |
| D4 | cr34_251203_113736 | DiSc | 64 | 1501 |
| D5 | sd29_230921_145256 | DiSc | 64 | 1516 |
| D6 | sd33_240110_115023 | DiSc | 64 | 1201 |
| U1 | cr08008 | UPROBE | 23 | 1050 |
| U2 | cr11005 | UPROBE | 23 | 1170 |
| U3 | cr15008 | UPROBE | 23 | 1080 |
| U4 | cr33010 | UPROBE | 23 | 1020 |
| U5 | sd21012 | UPROBE | 23 | 1051 |
| U6 | sd24010 | UPROBE | 23 | 1158 |
| U7 | sd26006 | UPROBE | 23 | 901 |
| U8 | sd27005 | UPROBE | 23 | 1112 |


All 17,654 retained trials are included. Row number identifies a trial within a recording. The files in `data/processed/` are the sole analysis inputs, one per penetration; these are compact features, not raw electrophysiology or complete epochs. [sessions.json](../data/sessions.json) gives file identities, source archive identities, sample rate, units, windows and timing definitions. [INPUT_MANIFEST.json](../data/INPUT_MANIFEST.json) and [FIELD_IDENTITIES.json](../data/FIELD_IDENTITIES.json) record file and array hashes.

## Shared schema

All fourteen NPZs contain only numeric arrays and load with `allow_pickle=False`:

| Field | Shape | Meaning |
|---|---|---|
| `energy` | 15 × contacts | Signed mean energy in raw-code order; aggregate reduction preserved |
| `trial_energy` | trials × contacts | Response minus baseline for each trial |
| `trial_baseline`, `trial_response` | trials × contacts | Mean absolute MUA in the inclusive baseline and response windows |
| `raw_events` | trials | Acquisition code; already acoustic identity for DiSc |
| `actual_events` | trials | Acoustic tone code 1–14 or broadband noise 15 |
| `analysis_onset_seconds` | trials | Final analysis onset in recording-clock seconds; see timing definition per session |
| `time_ms` | epoch samples | Onset-relative time at 0.5-ms spacing |
| `mean_contact_waveform` | 15 × epoch samples | Mean waveform across trials and contacts, in raw-code order |
| `contact_indices0` | contacts | Zero-based analyzed contact indices |

DiSc arrays have 64 contacts and 600 epoch samples; UPROBE arrays have 23 contacts and 900 samples. Mean energies preserve the original aggregate reduction and may differ from the mean of trial energies at floating-point roundoff. No clipping is applied to these stored signed energies. All sd27005 response fields and waveform summaries use its validated event-specific MUA TTL onsets. Baseline and response measurements refer to those same epochs; their difference equals the stored trial energies.

The source preprocessing for DiSc uses the saved 20 kHz configuration, 60 Hz notch, fourth-order zero-phase 300–3000 Hz MUA bandpass, rectification, Gaussian smoothing with sigma 5 ms, and resampling to 2 kHz; LFP uses 1–300 Hz. The supplied configuration specifies no additional reference. These settings describe the source preprocessing; raw-signal processing is not rerun by the compact-feature workflow. Physical amplitude calibration of the archived DiSc arrays remains unverified, so plots retain “source units.”

UPROBE provides device-supplied MUA at 2 kHz. Neural channels 1–23 are retained, channel 24 carries TTL; values remain stored acquisition counts with no extra software filtering, rectification, calibration or reference. Timing extraction is detailed in TIMING.md. Cross-probe amplitudes are not directly calibrated for comparison.

The physical DiSc has 128 available contacts, 64 wired/recorded and 64 unwired, as clarified by the authors. Analysis indexes 0–63 are displayed using the column/depth reshape (contact = 8×direction + depth). This does not authenticate which physical 64 contacts were wired or their spacing. UTH's 128 simulated contacts are a separate configuration.

## Panels and estimates

A/B use DiSc D6, sd33_240110_115023; D/E use UPROBE U5, sd21012. A shows the strongest-tone and BBN maps on the same within-session scale; D shows all 15 profiles. B/E show all-contact spatial correlations with trial-bootstrap intervals and selected-contact strengths with conditional SEM. C/F show all six/eight penetration correlations, group mean/CI, exact p and original clear-response symbols.

DiSc selects sixteen contacts separately for each tone. UPROBE selects one contiguous ten-contact region from the mean of all fourteen tone profiles; ties resolve to the first window. Correlations use all contacts. No channels are invented to represent unwired electrodes.

Raw acquisition and full processed epochs are intentionally excluded: these compact inputs suffice for Figure5 values and uncertainty. Additional analyses requiring raw waveforms, filtering or physical electrode registration would need the corresponding original data and metadata.

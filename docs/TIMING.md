# Stimulus identity and timing

The acquisition specification supplied by Yoshi through the author identifies the repeated acoustic sequence `[8,13,2,9,3,14,4,12,7,11,6,10,5,15,1]`. Codes 1–14 correspond to 354, 500, 707, 1000, 1414, 2000, 2828, 4000, 5656, 8000, 11312, 16000, 22624 and 32000 Hz. Code 15 is broadband noise.

UPROBE acquisition codes repeat `[2,3,...,15,1]` and map positionally to the acoustic sequence. DiSc codes already identify acoustic stimuli. `raw_events` retains the acquisition code and original bootstrap ordering; `actual_events` identifies frequency. All 8,542 UPROBE rows and all DiSc rows are checked, including incomplete final cycles. Frequency is never inferred from the neural response.

## Analysis onsets

[uprobe_events.csv](../data/timing/uprobe_events.csv) records the raw EV2, validated neural TTL and final analysis indices, in full-recording sample coordinates at 2,000 Hz. The `analysis_onset_seconds` field equals the final analysis index divided by 2,000 for UPROBE. sd27005 uses the event-specific MUA TTL edge: 617 trials have an offset of -1 sample from EV2 and 495 have an offset of -2. All 1,112 trials are retained. The other seven recordings use EV2 minus one sample, within one sample of their validated MUA TTL edges. Thus the eight recordings do not all use the same onset rule.

DiSc onsets are raw recording-clock trigger seconds before rounding to the processed 2-kHz grid. The original preprocessing uses `round((trigger_time - processed_time[0])*2000)`. The compact files do not establish the absolute processed time origin or an acoustic arrival delay. These timestamps must not be described as exact integer indices into a full processed recording.

Epoch axes span -50 through 399.5 ms for UPROBE and -100 through 199.5 ms for DiSc. Energy is mean absolute MUA over inclusive 0–50 ms (101 samples) minus inclusive -50 to -10 ms (81 samples). UPROBE aggregate energy pools trials/time before subtraction; DiSc averages per-trial differences. No new filtering, baseline clipping or fitted response shift is applied.

Timing coordinates do not determine physical electrode spacing, angular zero or cortical registration. Fixed stimulus order confounds frequency with stimulus history. Compact features support Figure 5 reproduction, not a new raw-signal timing analysis.

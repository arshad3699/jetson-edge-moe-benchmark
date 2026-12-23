# Data-quality audit

The audit covers all 15 inference runs in this milestone. It reads the raw stdout/stderr logs, command sidecars, telemetry JSONL files and experiment CSV; it does not run inference.

## Token accounting correction

All runs requested `n_predict=128`. Each raw prompt footer reports 263 prompt tokens and each decode footer reports 127 evaluation runs. These counts describe different events. In the pinned llama.cpp source, the first output token is sampled from logits produced by prompt evaluation. The CLI decrements the prediction budget for each sampled output. After output 128 reduces the budget to zero, the loop exits before evaluating that last sampled token. Thus 127 decode evaluations correspond to 128 generated outputs at the limit. There is no raw-log evidence of an early EOS/EOG, antiprompt, context-full or prompt-truncation stop. The exact identity of the final capped token is not exposed, so it could be an EOS at position 128 without being an early stop.

The earlier summary incorrectly described the first token as “accounted for during prompt evaluation.” It is now stated more precisely: it is sampled from the prompt’s final logits and does not require a separate decode evaluation.

## Energy correction

The original `runs.csv` `energy_j_approx` values match a trapezoidal integral from the first telemetry sample through the last. However, the first sample arrived about 0.82 s after the inference timer began. The audit adds an endpoint hold using the first observed VDD_IN reading across that initial unsampled interval. It reports the resulting full-window estimate in separate audit files; original CSVs and raw telemetry are unchanged.

The data record is at roughly 1 Hz: median interval 1.007 s and maximum interior gap 1.018 s. There are 11–24 samples per run, 287 samples total. The final sample was on average about 0.014 s before recorded run duration. The endpoint treatment is an estimate from nearest readings, not additional measured samples.

VDD_IN current power is integrated in W after conversion from mW. This is input-rail energy during inference and includes background/idle consumption. There was no idle baseline to subtract, and it is not GPU-only energy.

## Run and fairness checks

- Fifteen unique successful runs; three repetitions at each of 0, 4, 8, 12 and 16 GPU layers.
- Same model SHA256, prompt SHA256, verified prompt token count and common CLI settings across configurations.
- No detected CUDA, NvMap, allocation, evaluation or OOM errors.
- All runs retained; no outlier exclusion.
- Three preflight failures before inference are separately retained in `preflight_failures.csv` and are not counted as inference failures.
- Minimum available RAM was 1,862 MiB, minimum free swap 5,431 MiB and maximum temperature 60.687 °C.
- Configurations were run in fixed order and environmental activity was not isolated; see [limitations](limitations.md).

## Audit artifacts

- [Full machine-readable audit](artifacts/experiment/dense_data_quality_audit.json)
- [Per-run audit values](artifacts/experiment/dense_data_quality_audit.csv)
- [Corrected statistics](artifacts/experiment/dense_audit_summary.csv)
- [Original 15-run CSV](artifacts/experiment/runs.csv)
- [Export notes](artifacts/experiment/EXPORT_NOTES.md)

To regenerate the machine-readable audit and summary figures from the raw experiment directory, follow [reproduction instructions](reproduction.md).

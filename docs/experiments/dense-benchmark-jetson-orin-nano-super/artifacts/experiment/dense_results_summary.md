# Controlled dense benchmark summary — audited

Experiment `dense_longprompt_20261223T161504Z_run4` on Jetson Orin Nano Super. Llama 3.2 1B Instruct Q4_K_M, model SHA256 `6f85a640a97cf2bf5b8e764087b1e83da0fdb51d7c9fab7d0fece9385611df83`. The same prompt SHA256 `96f2a78457546479d815c6de01c94ce55acbd5a22c078194f4c4a89b7bed7dcd` was verified at 263 tokens for all runs. Each run requested 128 predicted tokens; all 15 reached that cap.

## Results

| GPU layers | Prompt tok/s mean ± SD (CV) | Decode tok/s mean ± SD (CV) | Load ms mean ± SD | Energy J/token mean ± SD (CV) |
|---:|---:|---:|---:|---:|
| 0 | 138.77 ± 13.31 (9.6%) | 6.73 ± 0.14 (2.0%) | 1586.59 ± 198.78 | 1.545 ± 0.010 (0.6%) |
| 4 | 200.71 ± 17.07 (8.5%) | 6.78 ± 0.12 (1.7%) | 1853.47 ± 111.06 | 1.498 ± 0.007 (0.4%) |
| 8 | 247.63 ± 9.23 (3.7%) | 7.72 ± 0.16 (2.1%) | 1998.70 ± 108.56 | 1.377 ± 0.036 (2.6%) |
| 12 | 348.51 ± 16.14 (4.6%) | 9.72 ± 0.06 (0.7%) | 2020.80 ± 228.71 | 1.185 ± 0.006 (0.5%) |
| 16 | 595.76 ± 22.26 (3.7%) | 17.06 ± 0.56 (3.3%) | 1970.91 ± 96.67 | 0.846 ± 0.006 (0.7%) |

All individual runs are retained in `runs.csv`, raw logs in `logs/`, and raw samples in `telemetry/`. Statistics use all three repetitions and sample standard deviation; no outliers were removed.

## Token accounting

The prompt footer reports 263 prompt tokens. Every command set `n_predict=128`; every log shows `n_predict = 128`, a prompt evaluation of 263 tokens, and 127 decode evaluation runs. These are not 127 generated tokens. In the pinned llama.cpp loop, the first output token is sampled from logits produced by prompt evaluation. Each sampled output decrements the prediction budget. When sample 128 reduces that budget to zero, the loop exits before decoding that final sampled token, so the perf footer counts 127 decode runs. No run logged an early EOS/EOG, antiprompt, context-full or input-truncation stop. The final capped token's identity is not exposed in these logs, so an EOS exactly at position 128 cannot be ruled out; it would still mean the 128-token limit was reached. Thus the actual output count is 128 in all 15 runs; decode throughput remains the llama.cpp footer rate.

## Energy audit

Raw `VDD_IN` readings are in mW as `current / average`; the [NVIDIA Jetson Linux R36.4.3 tegrastats guide](https://docs.nvidia.com/jetson/archives/r36.4.3/DeveloperGuide/AT/JetsonLinuxDevelopmentTools/TegrastatsUtility.html) defines these as current and average rail power and the interval option in milliseconds. The audit integrates the current reading in W with the trapezoidal rule. Sampling median interval was 1.007 s (maximum interior gap 1.018 s). The first sample arrived an average 0.821 s after the recorded inference timer began, so the corrected full-window estimate holds the first sample backward to t=0 and the final sample through the recorded end. The original `runs.csv` energy values integrate only between first and last samples and remain untouched. The endpoint-adjusted estimate is reported here and in `dense_audit_summary.csv`.

This estimates VDD_IN input-rail energy during the inference window. It includes system background/idle consumption; no idle baseline was measured or subtracted. It is not GPU-only energy. Rails present were VDD_IN, VDD_CPU_GPU_CV and VDD_SOC.

## Fairness and limitations

The model, prompt, context 512, batch 128, microbatch 128, four threads, seed 42, temperature 0 and top-p 1 match across all configurations. Only `-ngl` varied. The layer settings ran in fixed order (0, 4, 8, 12, 16), not randomized. Temperatures rose during the sequence; the peak was 60.69 °C. System utilization and VDD_IN power also varied. A pre-run health check about eight minutes before the experiment showed active Chrome/Firefox with high CPU use; Ollama, Docker and Tailscale were running. Telemetry is system-wide, so observed CPU/GPU activity includes other work. No per-run idle baseline or process-only RSS was captured. These results are repeatable for this run, but environmental and order effects limit causal attribution.

The earlier 12-token results remain preliminary and are not pooled with this 263-token experiment. Next, repeat a randomized or interleaved dense configuration order under a recorded quiet baseline if environmental isolation is possible, then review these findings before any MoE run.

## Audit files

- Machine-readable full audit: `dense_data_quality_audit.json`
- Per-run audit values: `dense_data_quality_audit.csv`
- Corrected statistics: `dense_audit_summary.csv`
- Original runs CSV and raw telemetry/logs are preserved unchanged.

# Dense LLM inference benchmark on Jetson Orin Nano Super

**Milestone 1 · controlled long-prompt benchmark · dense model only**

This milestone records 15 controlled inference runs of Llama 3.2 1B Instruct Q4_K_M on an NVIDIA Jetson Orin Nano Super. It compares CPU-only model execution with 4, 8, 12 and 16 layers offloaded to CUDA. Each configuration was run three times with the same verified 263-token prompt and a 128-token prediction limit.

## Key results

| GPU layers | Prompt throughput (tok/s) | Decode throughput (tok/s) | VDD_IN energy estimate (J/output token) |
|---:|---:|---:|---:|
| 0 | 138.77 ± 13.31 | 6.73 ± 0.14 | 1.545 ± 0.010 |
| 4 | 200.71 ± 17.07 | 6.78 ± 0.12 | 1.498 ± 0.007 |
| 8 | 247.63 ± 9.23 | 7.72 ± 0.16 | 1.377 ± 0.036 |
| 12 | 348.51 ± 16.14 | 9.72 ± 0.06 | 1.185 ± 0.006 |
| 16 | 595.76 ± 22.26 | 17.06 ± 0.56 | 0.846 ± 0.006 |

Values are mean ± sample standard deviation across three runs. The 16-layer setting led this experiment’s measured throughput and estimated energy per output token. This single-device, single-model experiment does not establish a generally optimal layer count.

![Dense prompt and decode throughput by offloaded layer count](artifacts/experiment/figures/dense_throughput.png)

![Endpoint-adjusted VDD_IN energy per generated token](artifacts/experiment/figures/dense_energy_per_token.png)

## Scope and integrity notes

- Prompt: 263 tokens, verified with the pinned `llama-cli` tokenizer output.
- Prediction limit: 128. The perf footer reports 127 decode evaluations because the final sampled output token is not decoded after the limit is reached. All 15 runs reached the 128-token limit; see [the token audit](data_quality_audit.md).
- Energy: endpoint-adjusted estimate from tegrastats VDD_IN current-power samples. It includes system background and idle consumption, subtracts no idle baseline, and is not GPU-only energy.
- Layer settings ran in fixed order. Background workloads were active and not fully isolated.
- Only dense-model experiments are complete. The OLMoE/MoE experiment and dense-versus-MoE comparison remain pending.
- The physical device was an Orin Nano Super. No physical experiment on an original Orin Nano is claimed.

## Files

- [Methodology](methodology.md)
- [Results and interpretation](results.md)
- [Data-quality audit](data_quality_audit.md)
- [Limitations](limitations.md)
- [Reproduction instructions](reproduction.md)
- [Publication export: complete dataset, logs and telemetry](artifacts/experiment/)
- Source experiment directory: `results/controlled/dense_longprompt_20261223T161504Z_run4/`.

The publication export contains copies of the verified run data and raw logs. It replaces the exact local repository-root string with `${REPO_ROOT}` in copied text files; it does not change measurements, telemetry, outputs or command settings. Original local evidence remains untouched.

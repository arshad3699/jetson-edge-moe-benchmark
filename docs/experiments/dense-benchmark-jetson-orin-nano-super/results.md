# Results

## Throughput, load time and energy

All cells show mean ± sample standard deviation over three repetitions. CV is sample SD divided by mean.

| GPU layers | Prompt tok/s | Prompt CV | Decode tok/s | Decode CV | Load time (ms) | VDD_IN energy (J/output token) |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 138.77 ± 13.31 | 9.6% | 6.73 ± 0.14 | 2.0% | 1,586.59 ± 198.78 | 1.545 ± 0.010 |
| 4 | 200.71 ± 17.07 | 8.5% | 6.78 ± 0.12 | 1.7% | 1,853.47 ± 111.06 | 1.498 ± 0.007 |
| 8 | 247.63 ± 9.23 | 3.7% | 7.72 ± 0.16 | 2.1% | 1,998.70 ± 108.56 | 1.377 ± 0.036 |
| 12 | 348.51 ± 16.14 | 4.6% | 9.72 ± 0.06 | 0.7% | 2,020.80 ± 228.71 | 1.185 ± 0.006 |
| 16 | 595.76 ± 22.26 | 3.7% | 17.06 ± 0.56 | 3.3% | 1,970.91 ± 96.67 | 0.846 ± 0.006 |

The original per-run measurements are available in [`runs.csv`](artifacts/experiment/runs.csv); corrected energy and independent statistics are in [`dense_audit_summary.csv`](artifacts/experiment/dense_audit_summary.csv). The original sample-only energy column in `runs.csv` is preserved. The audit’s endpoint-adjusted estimate is separate because the first telemetry sample did not coincide with inference start.

## Resource observations

Across the run set, minimum available RAM was 1,862 MiB, minimum free swap was 5,431 MiB and maximum recorded temperature was 60.687 °C. The CPU-only model configuration still showed GPU utilization because the GPU was shared with system activity. Process-only RSS was not captured; RAM values are system telemetry.

## Interpretation

Prompt processing improved at each tested offload level. Decode throughput was nearly unchanged between 0 and 4 layers, then increased for the 8, 12 and 16 layer configurations. Endpoint-adjusted VDD_IN energy per output token decreased over this tested sequence, while the sampled mean input power increased across the sequence. The shorter inference window at higher offload levels is part of that energy-per-token result.

These observations describe this model, prompt, software build, device and test session. They do not show that 16 layers is universally optimal. The benchmark ran configurations in fixed order under non-isolated system activity. Results from the earlier 12-token prompt are preliminary and are not combined with these 263-token results. MoE results are not yet available, so no dense-versus-MoE claim is made.

## Figures

- [Prompt and decode throughput, individual runs and mean ± SD](artifacts/experiment/figures/dense_throughput.png)
- [Endpoint-adjusted VDD_IN energy per output token](artifacts/experiment/figures/dense_energy_per_token.png)
- [Per-run tegrastats activity and input-rail traces](artifacts/experiment/figures/dense_telemetry_traces.png)

Each figure has a 300-DPI PNG and a PDF counterpart. Axes include units, legends identify configurations, and throughput/energy axes start at zero.

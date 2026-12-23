# Methodology

## Hardware and software

- Device: NVIDIA Jetson Orin Nano Super Developer Kit, 8 GB unified memory, Ampere GPU, compute capability 8.7.
- OS: Ubuntu 22.04.5 LTS; JetPack/L4T R36.4.7; CUDA 12.6.68.
- llama.cpp: commit `0827b2c1da299805288abbd556d869318f2b121e` (b4404).
- Inference executable: `llama.cpp/build-novmm/bin/llama-cli`, CUDA enabled, CUDA architecture 87, `GGML_CUDA_NO_VMM=ON`, release build. The executable reports `VMM: no` and `NO_VMM=1`. The separate VMM build was retained as a control and was not used.
- Observed power mode: 25 W. The benchmark did not change the mode or system configuration.
- Model: Llama 3.2 1B Instruct Q4_K_M, 807,694,464 bytes, SHA256 `6f85a640a97cf2bf5b8e764087b1e83da0fdb51d7c9fab7d0fece9385611df83`.

## Design

The independent variable was the number of transformer layers offloaded to the GPU: 0, 4, 8, 12 or 16. Each configuration had three sequential repetitions. The fixed settings were:

| Setting | Value |
|---|---:|
| Prompt tokens | 263, verified |
| Prediction limit | 128 |
| Context | 512 |
| Logical batch | 128 |
| Microbatch | 128 |
| CPU threads | 4 |
| Seed | 42 |
| Temperature | 0 |
| Top-p | 1 |

The exact prompt is in `artifacts/experiment/prompt.txt`; its SHA256 is `96f2a78457546479d815c6de01c94ce55acbd5a22c078194f4c4a89b7bed7dcd`. All command sidecars point to that prompt. The run order was fixed and sequential: 0, then 4, 8, 12 and 16 GPU layers, with three repetitions per setting.

## Measurements

Each run retained llama.cpp stdout and stderr, the exact command, a JSONL tegrastats telemetry trace, and a row in the long-form CSV. The perf footer supplies prompt-processing and decode rates, load time, total time, prompt evaluation tokens and decode evaluation runs.

tegrastats was sampled at a requested 1000 ms interval. Captured signals include RAM and swap, per-core CPU load/frequency, GR3D GPU utilization, thermal sensors, and the available `VDD_IN`, `VDD_CPU_GPU_CV` and `VDD_SOC` rails. NVIDIA documents the rail pair as current and average power in milliwatts and the sampling interval in milliseconds in its [Jetson Linux R36.4 tegrastats guide](https://docs.nvidia.com/jetson/archives/r36.4.3/DeveloperGuide/AT/JetsonLinuxDevelopmentTools/TegrastatsUtility.html).

Energy was recomputed from the current VDD_IN values, converting mW to W and applying trapezoidal integration. The first sample arrived about 0.82 s after the inference timer began. The reported corrected estimate holds the first observed reading backward to the timer start and the last reading through the recorded end. It therefore estimates the full inference-window input-rail energy. No idle baseline was measured or subtracted; background and idle power are included. This is not GPU-only energy.

## Statistics

All three repetitions are retained. The summary reports arithmetic mean, sample standard deviation (`ddof=1`) and coefficient of variation (`100 × sample SD / mean`). No outlier was discarded. Throughput statistics come from raw llama.cpp perf footers; endpoint-adjusted energy statistics come from the audit recomputation.

# Limitations

## Environment and ordering

The five offload settings ran in fixed sequential order: 0, 4, 8, 12, then 16 layers. They were not randomized or interleaved. Temperature rose during the sequence, reaching 60.687 °C. The near-run health check found active Chrome/Firefox with high CPU use; Ollama, Docker and Tailscale were also running. CPU/GPU activity and rail power varied between runs. System activity was not fully isolated, so order, thermal state and background load may affect configuration comparisons.

The CPU-only setting means no model layers were offloaded to CUDA. It does not mean the system GPU was idle: GPU utilization was present during those runs.

## Workload scope

The result covers one dense model, one quantization, one fixed prompt, one generation limit, one software build and one physical Jetson Orin Nano Super. It does not establish scaling across other models, prompts, quantizations, context lengths or devices. The 16-layer result is not a universal optimum. OLMoE/MoE inference remains pending, so no dense-versus-MoE comparison exists yet.

The prompt was 263 tokens, close to but not exactly 256. The requested output limit was 128. The decode perf footer counts 127 model evaluations because the last sampled output is not subsequently evaluated after the limit is reached; it is not a 127-token output run.

## Power and memory

VDD_IN energy includes background and idle draw during the inference window. No idle baseline was measured or subtracted. The endpoint-adjusted energy estimate extends the nearest sampled power value across an approximately 0.82-second initial telemetry gap. Its one-second sampling rate cannot resolve short power transients. It is not GPU-only energy.

System RAM and swap are available from telemetry, but process-only peak RSS was not captured. `nvidia-smi` on this platform did not provide usable GPU memory or utilization counters; utilization was read from tegrastats.

## Reference comparisons

This milestone contains no physical test of an original Orin Nano and no controlled hardware A/B comparison. Any published reference comparison requires a separate source audit and must be described as reference data, not measurements from this device.

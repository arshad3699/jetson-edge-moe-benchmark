# Reproduction

These instructions reproduce the dense run matrix on a compatible Jetson Orin Nano Super. They do not change power mode, clocks, swap, kernel settings or services. Use a quiet system where practical and record any background activity. Do not run another GPU inference workload concurrently.

## Requirements

- Ubuntu 22.04 / JetPack 6.x with CUDA and `tegrastats`.
- Python 3.10+, `matplotlib` (from repository `requirements.txt`), CMake and a CUDA compiler.
- The exact Llama 3.2 1B Instruct Q4_K_M file. This project excludes GGUF model files from Git.
- The pinned llama.cpp source at commit `0827b2c1da299805288abbd556d869318f2b121e`.

If the model file is not already present, use the repository downloader with the milestone's single-model config:

```bash
python3 scripts/download_models.py \
  --models-config docs/experiments/dense-benchmark-jetson-orin-nano-super/dense_model_config.yaml \
  --out models/
```

## Build and verify the no-VMM executable

The source repository's existing Jetson setup script builds the ordinary VMM configuration and must not be used to replace either existing build for this experiment. On a fresh checkout, obtain the pinned source and create a separate no-VMM build:

```bash
git clone https://github.com/ggerganov/llama.cpp.git llama.cpp
git -C llama.cpp checkout 0827b2c1da299805288abbd556d869318f2b121e
cmake -S llama.cpp -B llama.cpp/build-novmm \
  -DGGML_CUDA=ON -DGGML_CUDA_NO_VMM=ON \
  -DCMAKE_CUDA_ARCHITECTURES=87 -DCMAKE_BUILD_TYPE=Release
cmake --build llama.cpp/build-novmm --target llama-cli -j4
llama.cpp/build-novmm/bin/llama-cli --version
```

Confirm the banner includes `VMM: no`; inference must use `build-novmm/bin/llama-cli`. Do not overwrite the original VMM build. Hash the model and compare it with the expected value in [methodology](methodology.md).

## Prepare and verify the prompt

Create a new timestamped output directory; never reuse an experiment directory:

```bash
RUN_DIR="results/controlled/dense_longprompt_$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$RUN_DIR"
cp docs/experiments/dense-benchmark-jetson-orin-nano-super/artifacts/experiment/prompt.txt "$RUN_DIR/prompt.txt"
```

Verify with the no-VMM CLI and inspect stderr for `main: number of tokens in prompt = 263`:

```bash
llama.cpp/build-novmm/bin/llama-cli \
  -m models/llama-3.2-1b-instruct-q4km/Llama-3.2-1B-Instruct-Q4_K_M.gguf \
  -f "$RUN_DIR/prompt.txt" -n 0 -t 4 -ngl 0 -c 512 -b 128 -ub 128 \
  --temp 0 --seed 42 --verbose-prompt --simple-io \
  > "$RUN_DIR/tokenize.stdout.log" 2> "$RUN_DIR/tokenize.stderr.log"
```

Record the verified count, then run the guarded 15-run sequence:

```bash
printf '263\n' > "$RUN_DIR/prompt_token_count.txt"
python3 scripts/controlled_dense_run.py "$RUN_DIR"
```

The controller uses CPU-only, then 4/8/12/16 GPU layers, three repetitions each, sequentially. It writes one command sidecar, stdout, stderr and tegrastats JSONL per inference. It stops on the configured RAM, swap, temperature, timeout or allocation-error guards. Do not change the power mode or system configuration to work around a stop.

## Recompute the audit and figures

Use a separate empty output directory so the source experiment is not changed:

```bash
python3 scripts/audit_dense_benchmark.py \
  --experiment-dir "$RUN_DIR" \
  --output-dir "/tmp/$(basename "$RUN_DIR")-audit"
```

The audit script reads the run CSV, command sidecars, raw perf footers and telemetry JSONL files. It writes a machine-readable audit, per-run CSV, corrected summary CSV and throughput/energy figures. Review every failed check and retain failed runs; do not discard outliers silently.

## Publication export

To create a path-redacted copy of a completed experiment in a new empty directory:

```bash
python3 scripts/export_dense_benchmark.py \
  --experiment-dir "$RUN_DIR" \
  --preflight-csv results/controlled/preflight_failures.csv \
  --output-dir /tmp/dense-benchmark-publication-export
```

The export replaces only the exact local repository-root string in copied text files with `${REPO_ROOT}`. It does not alter original evidence, telemetry values, model files or compiled executables.

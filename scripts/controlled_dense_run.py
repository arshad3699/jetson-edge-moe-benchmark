#!/usr/bin/env python3
"""Guarded, sequential dense-model benchmark for the Jetson research run."""
from __future__ import annotations

import csv
import datetime as dt
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models/llama-3.2-1b-instruct-q4km/Llama-3.2-1B-Instruct-Q4_K_M.gguf"
BIN = ROOT / "llama.cpp/build-novmm/bin/llama-cli"
LAYERS = [0, 4, 8, 12, 16]
REPS = 3
LIMITS = {"ram_available_mb": 1024, "swap_free_mb": 1536, "temperature_c": 80.0}
OUT = Path(sys.argv[1]).resolve()
PROMPT = OUT / "prompt.txt"
CSV_PATH = OUT / "runs.csv"

def utc() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()

def read_mem() -> tuple[int, int]:
    vals = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith(("MemAvailable:", "SwapFree:")):
            k, v, *_ = line.split()
            vals[k.rstrip(":")] = int(v) // 1024
    return vals["MemAvailable"], vals["SwapFree"]

def max_temp() -> float | None:
    vals = []
    for p in Path("/sys/devices/virtual/thermal").glob("thermal_zone*/temp"):
        try:
            n = int(p.read_text().strip())
            vals.append(n / 1000 if n > 1000 else float(n))
        except (OSError, ValueError, TypeError):
            pass
    return max(vals) if vals else None

def stop_reason() -> str | None:
    ram, swap = read_mem()
    temp = max_temp()
    if ram < LIMITS["ram_available_mb"]:
        return f"available RAM below 1 GiB ({ram} MiB)"
    if swap < LIMITS["swap_free_mb"]:
        return f"free swap below 1.5 GiB ({swap} MiB)"
    if temp is not None and temp >= LIMITS["temperature_c"]:
        return f"temperature reached 80 C ({temp:.1f} C)"
    return None

def tegra_fields(line: str) -> dict:
    d = {"tegra_raw": line.rstrip()}
    m = re.search(r"RAM\s+(\d+)/(\d+)MB", line)
    if m: d.update(ram_used_mb=int(m.group(1)), ram_total_mb=int(m.group(2)))
    m = re.search(r"SWAP\s+(\d+)/(\d+)MB", line)
    if m: d.update(swap_used_mb=int(m.group(1)), swap_total_mb=int(m.group(2)))
    m = re.search(r"GR3D_FREQ\s+(\d+)%", line)
    if m: d["gpu_util_pct"] = int(m.group(1))
    m = re.search(r"CPU\s*\[([^\]]+)\]", line)
    if m:
        xs = [int(x) for x in re.findall(r"(\d+)%@", m.group(1))]
        if xs: d["cpu_util_avg_pct"] = sum(xs) / len(xs)
    for name in ("cpu", "gpu", "soc0", "soc1", "soc2", "tj"):
        m = re.search(rf"\b{name}@([\d.]+)C", line)
        if m: d[f"temp_{name}_c"] = float(m.group(1))
    for name in ("VDD_IN", "VDD_CPU_GPU_CV", "VDD_SOC"):
        m = re.search(rf"\b{name}\s+(\d+)mW(?:/(\d+)mW)?", line)
        if m:
            d[f"power_{name}_mw"] = int(m.group(1))
            if m.group(2): d[f"power_{name}_avg_mw"] = int(m.group(2))
    return d

def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    if {p.name for p in OUT.iterdir()} - {"prompt.txt", "prompt_token_count.txt"}:
        raise RuntimeError(f"refusing to use non-empty experiment directory: {OUT}")
    (OUT / "logs").mkdir()
    (OUT / "telemetry").mkdir()
    version = subprocess.run([str(BIN), "--version"], capture_output=True, text=True)
    manifest = {
        "experiment_id": OUT.name, "created_utc": utc(),
        "host": subprocess.check_output(["hostname"], text=True).strip(),
        "binary": str(BIN), "binary_version": (version.stdout or "") + (version.stderr or ""),
        "model": str(MODEL), "gpu_layers": LAYERS, "repetitions": REPS,
        "context": 512, "batch": 128, "microbatch": 128, "threads": 4,
        "seed": 42, "generation_tokens_requested": 128,
        "sampling": {"temperature": 0, "top_p": 1}, "stop_limits": LIMITS,
        "model_sha256": subprocess.check_output(["sha256sum", str(MODEL)], text=True).split()[0],
        "original_vmm_build_preserved": True,
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    if not BIN.exists() or not MODEL.exists():
        raise RuntimeError("NO-VMM binary or dense model missing")
    if "VMM: no" not in manifest["binary_version"]:
        raise RuntimeError("Selected binary did not report VMM: no")
    if not PROMPT.exists():
        raise RuntimeError("prompt.txt must be created and token count verified before execution")
    token_count = int((OUT / "prompt_token_count.txt").read_text().strip())
    if not 230 <= token_count <= 282:
        raise RuntimeError(f"verified prompt count {token_count} is outside the accepted ~256-token range")
    manifest["verified_prompt_tokens"] = token_count
    manifest["prompt_sha256"] = subprocess.check_output(["sha256sum", str(PROMPT)], text=True).split()[0]
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    rows = []
    fields = ["run_id", "layer_count", "rep", "status", "reason", "start_utc", "duration_s", "prompt_tokens", "generated_tokens", "decode_eval_tokens", "prompt_tok_s", "generation_tok_s", "load_ms", "total_ms", "peak_rss_mb", "ram_min_available_mb", "swap_min_free_mb", "temp_max_c", "gpu_util_mean_pct", "cpu_util_mean_pct", "vdd_in_mean_w", "vdd_in_peak_w", "energy_j_approx", "energy_j_per_generated_token", "warning_count", "stdout", "stderr", "telemetry"]
    with CSV_PATH.open("w", newline="") as cf:
        writer = csv.DictWriter(cf, fieldnames=fields); writer.writeheader(); cf.flush()
        for layer in LAYERS:
            for rep in range(1, REPS + 1):
                rid = f"ngl{layer}_r{rep}"
                start = utc()
                reason = stop_reason()
                if reason:
                    row = {"run_id": rid, "layer_count": layer, "rep": rep, "status": "skipped", "reason": reason, "start_utc": start}
                    rows.append(row); writer.writerow(row); cf.flush()
                    (OUT / "stop_reason.txt").write_text(reason + "\n"); break
                logbase = OUT / "logs" / rid
                telpath = OUT / "telemetry" / f"{rid}.jsonl"
                cmd = [str(BIN), "-m", str(MODEL), "-f", str(PROMPT), "-n", "128", "-t", "4", "-ngl", str(layer), "-c", "512", "-b", "128", "-ub", "128", "--temp", "0", "--top-p", "1", "--seed", "42", "--verbose-prompt", "--simple-io"]
                (logbase.with_suffix(".command.json")).write_text(json.dumps({"command": cmd, "start_utc": start}, indent=2) + "\n")
                tg = subprocess.Popen(["tegrastats", "--interval", "1000"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
                time.sleep(0.2)
                proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1)
                stdout_lines, stderr_lines, telem = [], [], []
                def drain(pipe, target):
                    for line in iter(pipe.readline, ""):
                        target.append(line)
                t1 = threading.Thread(target=drain, args=(proc.stdout, stdout_lines), daemon=True)
                t2 = threading.Thread(target=drain, args=(proc.stderr, stderr_lines), daemon=True)
                t1.start(); t2.start()
                samples = []
                t0 = time.monotonic(); last = t0; reason = None
                while proc.poll() is None:
                    line = tg.stdout.readline() if tg.stdout else ""
                    now = time.monotonic()
                    if line:
                        d = {"timestamp_utc": utc(), "elapsed_s": now - t0, **tegra_fields(line)}
                        ram, swap = read_mem(); d["mem_available_mb"] = ram; d["swap_free_mb"] = swap
                        samples.append(d)
                        with telpath.open("a") as tf: tf.write(json.dumps(d) + "\n")
                    if now - last >= 0.5:
                        reason = stop_reason()
                        if reason:
                            proc.terminate()
                            try: proc.wait(timeout=5)
                            except subprocess.TimeoutExpired: proc.kill(); proc.wait()
                            break
                        last = now
                    if now - t0 > 900:
                        reason = "900-second timeout"
                        proc.terminate()
                        try: proc.wait(timeout=5)
                        except subprocess.TimeoutExpired: proc.kill(); proc.wait()
                        break
                rc = proc.wait()
                try: tg.terminate(); tg.wait(timeout=3)
                except subprocess.TimeoutExpired: tg.kill(); tg.wait()
                t1.join(timeout=2); t2.join(timeout=2)
                outtext, errtext = "".join(stdout_lines), "".join(stderr_lines)
                logbase.with_suffix(".stdout.log").write_text(outtext)
                logbase.with_suffix(".stderr.log").write_text(errtext)
                combined = outtext + "\n" + errtext
                # Parse llama perf footer without importing repository code.
                def match(pat):
                    m = re.search(pat, combined, re.I); return m
                pm = match(r"prompt eval time\s*=\s*([\d.]+)\s*ms\s*/\s*(\d+)\s*tokens.*?([\d.]+)\s*tokens per second")
                gm = match(r"(?<!prompt )\beval time\s*=\s*([\d.]+)\s*ms\s*/\s*(\d+)\s*runs.*?([\d.]+)\s*tokens per second")
                lm = match(r"load time\s*=\s*([\d.]+)\s*ms")
                tm = match(r"total time\s*=\s*([\d.]+)\s*ms")
                warnings = re.findall(r"NvMap|CUDA.*(?:alloc|fail)|alloc.*fail|out of memory|oom|assertion failed", combined, re.I)
                status = "success" if rc == 0 and pm and gm and not warnings and not reason else "failed"
                if warnings: reason = "; ".join(sorted(set(warnings)))
                powers = [x.get("power_VDD_IN_mw", 0) / 1000 for x in samples if x.get("power_VDD_IN_mw") is not None]
                energy = None
                if len(samples) >= 2 and all("power_VDD_IN_mw" in x for x in samples):
                    energy = sum((samples[i]["power_VDD_IN_mw"] + samples[i+1]["power_VDD_IN_mw"]) / 2000 * (samples[i+1]["elapsed_s"] - samples[i]["elapsed_s"]) for i in range(len(samples)-1))
                rss = re.findall(r"maximum resident set size\s*[:=]\s*(\d+)", combined, re.I)
                decode_tokens = int(gm.group(2)) if gm else None
                # llama.cpp accounts the first generated token in prompt evaluation;
                # its decode footer therefore reports n_predict - 1 on capped runs.
                actual_generated = min(128, decode_tokens + 1) if decode_tokens is not None and rc == 0 else decode_tokens
                row = {"run_id": rid, "layer_count": layer, "rep": rep, "status": status, "reason": reason or (f"exit_code={rc}" if rc else ""), "start_utc": start, "duration_s": round(time.monotonic()-t0, 3), "prompt_tokens": int(pm.group(2)) if pm else None, "generated_tokens": actual_generated, "decode_eval_tokens": decode_tokens, "prompt_tok_s": float(pm.group(3)) if pm else None, "generation_tok_s": float(gm.group(3)) if gm else None, "load_ms": float(lm.group(1)) if lm else None, "total_ms": float(tm.group(1)) if tm else None, "peak_rss_mb": int(rss[-1]) / 1024 if rss else None, "ram_min_available_mb": min((x["mem_available_mb"] for x in samples), default=None), "swap_min_free_mb": min((x["swap_free_mb"] for x in samples), default=None), "temp_max_c": max((x.get("temp_tj_c", 0) for x in samples), default=None), "gpu_util_mean_pct": sum(x["gpu_util_pct"] for x in samples if "gpu_util_pct" in x) / max(1, sum("gpu_util_pct" in x for x in samples)), "cpu_util_mean_pct": sum(x["cpu_util_avg_pct"] for x in samples if "cpu_util_avg_pct" in x) / max(1, sum("cpu_util_avg_pct" in x for x in samples)), "vdd_in_mean_w": sum(powers)/len(powers) if powers else None, "vdd_in_peak_w": max(powers) if powers else None, "energy_j_approx": energy, "energy_j_per_generated_token": energy / actual_generated if energy and actual_generated else None, "warning_count": len(warnings), "stdout": str(logbase.with_suffix('.stdout.log').relative_to(ROOT)), "stderr": str(logbase.with_suffix('.stderr.log').relative_to(ROOT)), "telemetry": str(telpath.relative_to(ROOT))}
                rows.append(row); writer.writerow(row); cf.flush()
                (OUT / "run_index.json").write_text(json.dumps(rows, indent=2) + "\n")
                print(f"{rid}: {status}; prompt={row['prompt_tokens']} tokens; generation={row['generated_tokens']} tokens; reason={row['reason']}", flush=True)
                if reason or warnings or rc != 0:
                    (OUT / "stop_reason.txt").write_text((reason or f"exit_code={rc}") + "\n")
                    print("Safety stop: no further runs will be launched.", flush=True)
                    break
            if stop_reason() or (OUT / "stop_reason.txt").exists(): break
    return 0

if __name__ == "__main__":
    try: sys.exit(main())
    except Exception as e:
        print(f"controlled_dense_run: {e}", file=sys.stderr)
        sys.exit(2)

#!/usr/bin/env python3
"""Re-audit a controlled llama.cpp dense run and regenerate summary figures.

This reads only recorded logs, sidecars, CSV and JSONL telemetry. It does not
run inference or alter the source experiment directory.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import re
import statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LAYERS = [0, 4, 8, 12, 16]
COMMON = {"n": "128", "threads": "4", "ctx": "512", "batch": "128",
          "microbatch": "128", "temp": "0", "top_p": "1", "seed": "42"}
COLORS = {0: "#0072B2", 4: "#E69F00", 8: "#009E73", 12: "#D55E00", 16: "#7B61A8"}

def arg(cmd: list[str], flag: str) -> str:
    return cmd[cmd.index(flag) + 1]

def mean_sd(values: list[float]) -> dict:
    mean = statistics.mean(values)
    sd = statistics.stdev(values) if len(values) > 1 else None
    return {"mean": mean, "sample_sd": sd,
            "cv_pct": 100 * sd / mean if sd is not None and mean else None,
            "min": min(values), "max": max(values)}

def footer(pattern: str, text: str):
    return re.search(pattern, text, re.I)

def energy_window(samples: list[dict], duration: float) -> tuple[float, float]:
    samples = sorted(samples, key=lambda x: x["elapsed_s"])
    t = [float(x["elapsed_s"]) for x in samples]
    p = [float(x["power_VDD_IN_mw"]) / 1000 for x in samples]
    sampled = sum((p[i] + p[i + 1]) / 2 * (t[i + 1] - t[i])
                  for i in range(len(t) - 1))
    adjusted = sampled + p[0] * t[0] + p[-1] * max(0.0, duration - t[-1])
    return sampled, adjusted

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--experiment-dir", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True,
                    help="A new or empty directory; source data is never modified.")
    ns = ap.parse_args()
    exp = ns.experiment_dir.resolve()
    out = ns.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise SystemExit(f"refusing to overwrite non-empty output directory: {out}")
    runs = list(csv.DictReader((exp / "runs.csv").open()))
    manifest = json.loads((exp / "manifest.json").read_text())
    prompt = exp / "prompt.txt"
    prompt_sha = hashlib.sha256(prompt.read_bytes()).hexdigest()
    model_rel = Path("models/llama-3.2-1b-instruct-q4km/Llama-3.2-1B-Instruct-Q4_K_M.gguf")
    repo_root = exp.parents[2]
    model = repo_root / model_rel
    model_sha = hashlib.sha256(model.read_bytes()).hexdigest() if model.exists() else None
    per_run, cfgs, errors = [], [], []
    all_samples = []
    for record in runs:
        run_id = record["run_id"]
        side = json.loads((exp / "logs" / f"{run_id}.command.json").read_text())
        cmd = side["command"]
        cfg = {"model": arg(cmd, "-m"), "prompt": arg(cmd, "-f"),
               "n": arg(cmd, "-n"), "threads": arg(cmd, "-t"),
               "ngl": int(arg(cmd, "-ngl")), "ctx": arg(cmd, "-c"),
               "batch": arg(cmd, "-b"), "microbatch": arg(cmd, "-ub"),
               "temp": arg(cmd, "--temp"), "top_p": arg(cmd, "--top-p"),
               "seed": arg(cmd, "--seed")}
        cfgs.append(cfg)
        text = ((exp / "logs" / f"{run_id}.stderr.log").read_text(errors="replace") + "\n" +
                (exp / "logs" / f"{run_id}.stdout.log").read_text(errors="replace"))
        pm = footer(r"prompt eval time\s*=\s*([\d.]+)\s*ms\s*/\s*(\d+)\s*tokens.*?([\d.]+)\s*tokens per second", text)
        dm = footer(r"(?<!prompt )\beval time\s*=\s*([\d.]+)\s*ms\s*/\s*(\d+)\s*runs.*?([\d.]+)\s*tokens per second", text)
        lm = footer(r"load time\s*=\s*([\d.]+)\s*ms", text)
        tm = footer(r"total time\s*=\s*([\d.]+)\s*ms", text)
        gen = footer(r"generate: n_ctx\s*=\s*(\d+), n_batch\s*=\s*(\d+), n_predict\s*=\s*(\d+)", text)
        stop = re.findall(r"\[end of text\]|found an EOG token|found antiprompt|context full.*stopping|input too long: skipped", text, re.I)
        if re.search(r"NvMap|CUDA error|out of memory|failed to eval|assertion failed|alloc(?:ation)? failed", text, re.I):
            errors.append(run_id)
        tp = exp / "telemetry" / f"{run_id}.jsonl"
        samples = [json.loads(x) for x in tp.read_text().splitlines() if x.strip()]
        all_samples.extend(samples)
        duration = float(record["duration_s"])
        e_sampled, e_full = energy_window(samples, duration)
        times = [float(x["elapsed_s"]) for x in samples]
        gaps = [times[i + 1] - times[i] for i in range(len(times) - 1)]
        decode = int(dm.group(2)) if dm else None
        limit = int(gen.group(3)) if gen else int(cfg["n"])
        actual = min(limit, decode + 1) if decode is not None and not stop else None
        row = {"run_id": run_id, "gpu_layers": cfg["ngl"],
               "repetition": int(record["rep"]), "status": record["status"],
               "prompt_tokens": int(pm.group(2)) if pm else None,
               "requested_prediction_limit": limit,
               "footer_context": int(gen.group(1)) if gen else None,
               "footer_batch": int(gen.group(2)) if gen else None,
               "actual_generated_tokens_inferred": actual,
               "decode_eval_runs": decode,
               "prompt_tok_s": float(pm.group(3)) if pm else None,
               "generation_tok_s": float(dm.group(3)) if dm else None,
               "load_ms": float(lm.group(1)) if lm else None,
               "total_ms": float(tm.group(1)) if tm else None,
               "duration_s": duration, "stop_markers": stop,
               "telemetry_samples": len(samples),
               "first_sample_elapsed_s": times[0], "last_sample_elapsed_s": times[-1],
               "maximum_sample_gap_s": max(gaps),
               "sampled_interval_energy_j": e_sampled,
               "source_runs_csv_energy_j": float(record["energy_j_approx"]) if record.get("energy_j_approx") else None,
               "endpoint_adjusted_energy_j": e_full,
               "energy_j_per_actual_token": e_full / actual if actual else None,
               "mean_vdd_in_w": statistics.mean(x["power_VDD_IN_mw"] for x in samples) / 1000,
               "mean_cpu_util_pct": statistics.mean(x["cpu_util_avg_pct"] for x in samples),
               "mean_gpu_util_pct": statistics.mean(x["gpu_util_pct"] for x in samples),
               "maximum_tj_c": max(x["temp_tj_c"] for x in samples),
               "minimum_available_ram_mb": min(x["mem_available_mb"] for x in samples),
               "minimum_free_swap_mb": min(x["swap_free_mb"] for x in samples)}
        per_run.append(row)

    settings_match = all(all(c[k] == v for k, v in COMMON.items()) for c in cfgs)
    model_same = len({c["model"] for c in cfgs}) == 1
    prompt_same = len({c["prompt"] for c in cfgs}) == 1
    model_path_matches = all(Path(c["model"]).resolve() == model.resolve() for c in cfgs)
    prompt_path_matches = all(Path(c["prompt"]).resolve() == prompt.resolve() for c in cfgs)
    groups = {str(n): [x for x in per_run if x["gpu_layers"] == n] for n in LAYERS}
    summary = {}
    for n, group in groups.items():
        summary[n] = {key: mean_sd([float(x[key]) for x in group if x[key] is not None])
                      for key in ("prompt_tok_s", "generation_tok_s", "load_ms", "total_ms",
                                  "endpoint_adjusted_energy_j", "energy_j_per_actual_token",
                                  "mean_vdd_in_w", "mean_cpu_util_pct", "mean_gpu_util_pct",
                                  "maximum_tj_c", "minimum_available_ram_mb", "minimum_free_swap_mb")}
    all_gaps = [x["maximum_sample_gap_s"] for x in per_run]
    checks = {"15_unique_runs": len(per_run) == 15 and len({x["run_id"] for x in per_run}) == 15,
              "expected_layer_matrix": all(len(groups[str(n)]) == 3 for n in LAYERS),
              "same_model_and_prompt_paths": model_same and prompt_same,
              "command_paths_match_model_and_prompt_hashes": model_path_matches and prompt_path_matches,
              "common_benchmark_settings": settings_match,
              "all_263_prompt_tokens": all(x["prompt_tokens"] == 263 for x in per_run),
              "all_128_limits_and_outputs": all(x["requested_prediction_limit"] == 128 and x["actual_generated_tokens_inferred"] == 128 for x in per_run),
              "footer_context_batch_and_limit_match": all(x["footer_context"] == 512 and x["footer_batch"] == 128 and x["requested_prediction_limit"] == 128 for x in per_run),
              "all_status_success": all(x["status"] == "success" for x in per_run),
              "no_early_stop_diagnostics": all(not x["stop_markers"] for x in per_run),
              "no_cuda_or_allocation_errors": not errors,
              "sampled_energy_matches_original_csv": all(abs(x["sampled_interval_energy_j"] - x["source_runs_csv_energy_j"]) < 1e-8 for x in per_run),
              "interior_sampling_gaps_below_1_5s": max(all_gaps) < 1.5,
              "model_hash_matches_manifest": model_sha is None or model_sha == manifest["model_sha256"],
              "prompt_hash_matches_manifest": prompt_sha == manifest["prompt_sha256"]}
    report = {"experiment_id": exp.name, "audit_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
              "experiment_dir": exp.name, "model_sha256": model_sha or manifest["model_sha256"],
              "prompt_sha256": prompt_sha, "checks": checks,
              "token_accounting": {"prompt_tokens": 263, "prediction_limit": 128,
                  "decode_eval_runs": 127, "actual_output_tokens_inferred": 128,
                  "explanation": "The first output token is sampled from the prompt's final logits. The CLI decrements n_predict for each sampled token and exits after token 128 before decoding that final token; the footer therefore reports 127 decode evaluations. No early-stop diagnostic was logged. The final capped token identity is not exposed."},
              "energy_method": "Trapezoidal integration of instantaneous VDD_IN mW readings converted to W, with nearest-sample endpoint holds over the unsampled start/end parts of the recorded inference duration. This is an estimate; background/idle consumption is included and no idle baseline is subtracted. Not GPU-only energy.",
              "tegrastats": {"samples": len(all_samples), "rails": ["VDD_IN", "VDD_CPU_GPU_CV", "VDD_SOC"],
                  "maximum_interior_gap_s": max(all_gaps), "maximum_temperature_c": max(x["maximum_tj_c"] for x in per_run),
                  "minimum_available_ram_mb": min(x["minimum_available_ram_mb"] for x in per_run),
                  "minimum_free_swap_mb": min(x["minimum_free_swap_mb"] for x in per_run)},
              "error_runs": errors, "statistics": summary, "runs": per_run}
    out.mkdir(parents=True, exist_ok=True)
    (out / "dense_data_quality_audit.json").write_text(json.dumps(report, indent=2) + "\n")
    with (out / "dense_data_quality_audit.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(per_run[0])); writer.writeheader(); writer.writerows(per_run)
    with (out / "dense_audit_summary.csv").open("w", newline="") as f:
        fields = ["gpu_layers"] + [f"{m}_{s}" for m in summary["0"] for s in ("mean", "sample_sd", "cv_pct")]
        writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader()
        for n, values in summary.items():
            row = {"gpu_layers": n}
            for metric, stats in values.items():
                for stat, value in stats.items():
                    if stat in ("mean", "sample_sd", "cv_pct"): row[f"{metric}_{stat}"] = value
            writer.writerow(row)
    figdir = out / "figures"; figdir.mkdir()
    raw = per_run
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
    for ax, key, title, ylabel in [(axes[0], "prompt_tok_s", "Prompt processing", "Prompt throughput (tokens/s)"),
                                   (axes[1], "generation_tok_s", "Autoregressive decoding", "Decode throughput (tokens/s)")]:
        for n in LAYERS:
            vals = [x[key] for x in raw if x["gpu_layers"] == n]
            ax.scatter([n - .12, n, n + .12], vals, color=COLORS[n], label=f"{n} GPU layers", s=34)
            ax.errorbar(n, statistics.mean(vals), yerr=statistics.stdev(vals), fmt="D", color="black", capsize=4,
                        markersize=5, label="Mean ± sample SD" if n == 0 else None)
        ax.set(title=title, xlabel="GPU offloaded layers", ylabel=ylabel, xticks=LAYERS); ax.set_ylim(bottom=0); ax.grid(alpha=.25)
    axes[1].legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle("Llama 3.2 1B Q4_K_M · Jetson Orin Nano Super\n263 prompt tokens · 128 output tokens · n=3/configuration")
    fig.tight_layout(); fig.savefig(figdir / "dense_throughput.png", dpi=300, bbox_inches="tight"); fig.savefig(figdir / "dense_throughput.pdf", bbox_inches="tight"); plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for n in LAYERS:
        vals = [x["energy_j_per_actual_token"] for x in raw if x["gpu_layers"] == n]
        ax.scatter([n - .12, n, n + .12], vals, color=COLORS[n], label=f"{n} GPU layers", s=36)
        ax.errorbar(n, statistics.mean(vals), yerr=statistics.stdev(vals), fmt="D", color="black", capsize=4,
                    markersize=5, label="Mean ± sample SD" if n == 0 else None)
    ax.set(title="Endpoint-adjusted VDD_IN energy per generated token", xlabel="GPU offloaded layers",
           ylabel="Energy (J / generated token)", xticks=LAYERS); ax.set_ylim(bottom=0); ax.grid(alpha=.25); ax.legend(frameon=False, fontsize=8, ncol=2)
    fig.tight_layout(); fig.savefig(figdir / "dense_energy_per_token.png", dpi=300, bbox_inches="tight"); fig.savefig(figdir / "dense_energy_per_token.pdf", bbox_inches="tight"); plt.close(fig)
    if not all(checks.values()):
        print(json.dumps(checks, indent=2))
        return 1
    print(f"Audit complete: {len(per_run)} runs; output -> {out}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())

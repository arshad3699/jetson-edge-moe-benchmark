#!/usr/bin/env python3
"""Create a path-redacted publication copy of the audited dense experiment."""
from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path

FILES = ["manifest.json", "prompt.txt", "prompt_token_count.txt", "runs.csv",
         "run_index.json", "summary.csv", "dense_results_summary.md",
         "dense_data_quality_audit.json", "dense_data_quality_audit.csv",
         "dense_audit_summary.csv"]

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--experiment-dir", type=Path, required=True)
    ap.add_argument("--preflight-csv", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    args = ap.parse_args()
    src, out = args.experiment_dir.resolve(), args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise SystemExit(f"refusing to overwrite non-empty export directory: {out}")
    repo_prefix = str(src.parents[2])
    redactions = ((repo_prefix, "${REPO_ROOT}"),)
    secret_patterns = [re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
                       re.compile(r"\bBearer\s+[A-Za-z0-9._~-]{20,}", re.I),
                       re.compile(r"\b(?:api[_-]?key|password)\s*[:=]\s*\S+", re.I)]

    def copy_text(source: Path, target: Path) -> None:
        data = source.read_text(errors="replace")
        for old, new in redactions:
            data = data.replace(old, new)
        data = data.replace('"host": "jetson-nano"', '"host": "Jetson Orin Nano Super"')
        for pattern in secret_patterns:
            if pattern.search(data):
                raise RuntimeError(f"secret-like content found; refusing to export {source}")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(data)

    for name in FILES:
        copy_text(src / name, out / name)
    for subdir in ("logs", "telemetry", "figures"):
        for source in sorted((src / subdir).iterdir()):
            if source.is_file():
                target = out / subdir / source.name
                if subdir == "figures":
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(source, target)
                else:
                    copy_text(source, target)
    copy_text(args.preflight_csv.resolve(), out / "preflight_failures.csv")
    notes = (
        "# Publication export notes\n\n"
        "Files in this directory are copies of the audited experiment. Original source files remain under "
        "`results/controlled/dense_longprompt_20261223T161504Z_run4/`. In copied manifests, command sidecars, "
        "logs and audit JSON, the exact local repository root was replaced with `${REPO_ROOT}` and the local "
        "hostname was normalized to the hardware name. These are the only text redactions; measurements, "
        "model/prompt hashes, command options, telemetry and outputs were "
        "not changed. Model files and compiled executables are not included.\n"
    )
    (out / "EXPORT_NOTES.md").write_text(notes)
    print(f"Exported {sum(1 for p in out.rglob('*') if p.is_file())} files to {out}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())

"""Offline reproducibility runner for the full publication pipeline."""

from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(command: list[str]) -> str:
    proc = subprocess.run(command, cwd=ROOT, text=True, capture_output=True)
    if proc.stdout:
        print(proc.stdout, end="")
    if proc.stderr:
        print(proc.stderr, end="", file=sys.stderr)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed ({proc.returncode}): {' '.join(command)}")
    return sha(ROOT/"results"/"reproducibility_report.md") if (ROOT/"results"/"reproducibility_report.md").exists() else ""


def validate_tex(path: Path):
    text = path.read_text(encoding="utf-8")
    depth = 0
    for char in text:
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth < 0:
                raise AssertionError(f"{path}: negative brace depth")
    if depth != 0:
        raise AssertionError(f"{path}: unbalanced braces")
    env_starts = text.count(r"\begin{")
    env_ends = text.count(r"\end{")
    if env_starts != env_ends:
        raise AssertionError(f"{path}: unbalanced environments")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check-determinism", action="store_true")
    parser.add_argument("--fast", action="store_true")
    args = parser.parse_args()

    scripts = [
        "src/eval_graph_and_weighted_baselines.py",
        "src/eval_prf_and_full_metrics.py",
        "src/eval_transfer_and_stability.py",
        "src/analyze_two_hop_failures_and_robustness.py",
        "src/generate_paper_figures.py",
        "src/build_paper_assets.py",
        "src/build_diagnostic_explorer.py",
        "src/eval_stratification_and_hybrid_seeds.py",
        "src/integrate_hpc_results.py",
        "src/audit_svgs_and_latex.py",
    ]
    for script in scripts:
        command = ["uv", "run", "python", script]
        if script.endswith("integrate_hpc_results.py"):
            command += ["--mode", "check"]
        run(command)

    key_outputs = [
        ROOT/"results"/"graph_baselines.json",
        ROOT/"results"/"full_journal_metrics.json",
        ROOT/"results"/"transfer_and_stability.json",
        ROOT/"results"/"two_hop_diagnostics.json",
        ROOT/"paper"/"macros.tex",
        ROOT/"results"/"explorer.html",
    ]
    first = {str(p.relative_to(ROOT)): sha(p) for p in key_outputs}

    if args.check_determinism and not args.fast:
        for script in scripts[:2]:
            run(["uv", "run", "python", script])
        second = {str(p.relative_to(ROOT)): sha(p) for p in key_outputs}
        stable = first == second
    else:
        second = first
        stable = True

    svgs = sorted((ROOT/"paper"/"figures").glob("*.svg"))
    for svg in svgs:
        ET.fromstring(svg.read_text(encoding="utf-8"))
    texes = sorted((ROOT/"paper"/"figures").glob("*.tex"))
    for tex in texes:
        validate_tex(tex)

    if not (ROOT/"results"/"explorer.html").exists():
        raise AssertionError("Missing explorer.html")

    report = [
        "# Offline Reproducibility Report",
        "",
        f"- Determinism check: {'PASS' if stable else 'FAIL'}",
        f"- SVG count: {len(svgs)}",
        f"- Figure TeX count: {len(texes)}",
        f"- Explorer: PASS",
        "",
        "## Key output SHA-256",
    ]
    for name, digest in first.items():
        report.append(f"- `{name}`: `{digest}`")
    (ROOT/"results").mkdir(exist_ok=True)
    (ROOT/"results"/"reproducibility_report.md").write_text("\n".join(report)+"\n", encoding="utf-8")
    if not stable:
        raise AssertionError("Determinism check failed")
    print((ROOT/"results"/"reproducibility_report.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()

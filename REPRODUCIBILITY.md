# Reproducibility Guide

## Environment

This repository uses Python and `uv` from `pyproject.toml`. The environment is intentionally zero-new-package: do not run `pip install` or edit `pyproject.toml` or `uv.lock`. Every command below uses `uv run python`.

Expected layout:

```text
data/        prepared datasets and offline annotation caches
results/     JSON, Markdown, timing, table, and audit artifacts
src/         offline experiments, asset generation, and HPC integration
paper/       manuscript, macros, bibliography, tables, and figures
scripts/     HPC resume and GPU launch scripts
tests/       unittest suite
```

## Determinism and artifact checks

```bash
uv run python src/reproduce_all_offline.py --check-determinism
sha256sum results/*.json results/*.md paper/macros.tex paper/main.tex
```

The reproducibility runner executes the core baselines, stratification experiment, figure and asset builders, explorer, HPC status check, and audit. It verifies key output SHA-256 values across repeated runs.

## Offline reproduction table

| Step | Script | Primary outputs | Paper mapping |
|---|---|---|---|
| Graph, weighted, PPR baselines | `src/eval_graph_and_weighted_baselines.py` | `results/graph_baselines.json` | Fig. 1/2/6, baseline tables |
| PRF and full metrics | `src/eval_prf_and_full_metrics.py` | `results/full_journal_metrics.json` | Main tables and significance |
| Locked rescue | `src/eval_hotpot_locked_and_rescue.py` | `results/hotpotqa_locked_eval_1000.json` | diagnostics/taxonomy |
| Transfer/stability | `src/eval_transfer_and_stability.py` | `results/transfer_and_stability.json` | Fig. 8, cross-validation appendix |
| Diagnostics | `src/analyze_two_hop_failures_and_robustness.py` | `results/two_hop_diagnostics.json` | Figs. 3-5, diagnostic tables |
| Stratification/hybrid/adaptive beta | `src/eval_stratification_and_hybrid_seeds.py` | `results/stratification_and_hybrid.{json,md,tex}` | Tab. stratification, Fig. 9 |
| Figures | `src/generate_paper_figures.py` | `paper/figures/fig*.{svg,tex}` | Figs. 1-9 |
| Manuscript assets | `src/build_paper_assets.py` | `paper/macros.tex`, `paper/main.tex`, `paper/tables/*.tex` | complete manuscript |
| Explorer | `src/build_diagnostic_explorer.py` | `results/explorer.html` | qualitative diagnostics |
| Audit | `src/audit_svgs_and_latex.py` | `results/svg_latex_audit.json` | structural verification |

## Push-button offline pipeline

```bash
make help
make baselines
make stratify
make figures
make assets
make explorer
make audit
make test
make reproduce
```

## Post-HPC resumption checklist

1. Resume the 2Wiki ReLiK cache:
   ```bash
   sbatch scripts/resume_2wiki_relik.sbatch
   ```
2. Run BGE shared-pool and cross-encoder evaluation:
   ```bash
   sbatch scripts/run_shared_pool_and_cross_encoder.sbatch
   ```
3. Run QA reader EM/F1 evaluation:
   ```bash
   sbatch scripts/run_qa_reader.sbatch
   ```
4. Inspect completion without modifying results or paper:
   ```bash
   make hpc-check
   ```
5. Exercise synthetic integration only in an isolated temporary directory:
   ```bash
   make hpc-dryrun
   ```
6. Apply real results only after all 2Wiki 1,000 cache, shared-pool/cross-encoder, and QA reader outputs pass strict schema/count checks:
   ```bash
   make integrate-hpc
   ```

The apply mode refuses partial, corrupt, or synthetic inputs and only replaces pending macros after complete real validation.

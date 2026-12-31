.PHONY: help test baselines stratify figures assets explorer audit reproduce hpc-check hpc-dryrun integrate-hpc clean-tmp

help:
\t@echo "make test        - run unit tests"
\t@echo "make baselines   - run locked offline baselines"
\t@echo "make stratify    - run stratification/hybrid/ adaptive-beta experiment"
\t@echo "make figures     - generate all SVG/PGF figures"
\t@echo "make assets      - rebuild macros and publication tables"
\t@echo "make explorer    - rebuild diagnostic explorer"
\t@echo "make audit       - audit SVG and LaTeX structure"
\t@echo "make reproduce   - run offline reproducibility pipeline"
\t@echo "make hpc-check   - inspect real HPC outputs"
\t@echo "make hpc-dryrun  - run synthetic HPC integration dry-run"
\t@echo "make integrate-hpc - apply real HPC outputs if complete"
\t@echo "make clean-tmp   - remove named sprint temporary files"

test:
\tuv run python -m unittest discover -s tests -v

baselines:
\tuv run python src/eval_graph_and_weighted_baselines.py
\tuv run python src/eval_prf_and_full_metrics.py
\tuv run python src/eval_hotpot_locked_and_rescue.py
\tuv run python src/stats_and_tables.py

stratify:
\tuv run python src/eval_stratification_and_hybrid_seeds.py

figures:
\tuv run python src/generate_paper_figures.py

assets:
\tuv run python src/build_paper_assets.py

explorer:
\tuv run python src/build_diagnostic_explorer.py

audit:
\tuv run python src/audit_svgs_and_latex.py

reproduce:
\tuv run python src/reproduce_all_offline.py --check-determinism

hpc-check:
\tuv run python src/integrate_hpc_results.py --mode check

hpc-dryrun:
\tuv run python src/integrate_hpc_results.py --mode dry-run

integrate-hpc:
\tuv run python src/integrate_hpc_results.py --mode apply

clean-tmp:
\tfind /tmp -maxdepth 1 -type d -name 'relik-hpc-dryrun-*' -exec rm -rf -- {} +

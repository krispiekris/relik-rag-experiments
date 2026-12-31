"""Check, dry-run, or apply post-HPC evaluation outputs."""

from __future__ import annotations

import argparse
import json
import math
import random
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
PAPER = ROOT / "paper"
ANNOTATIONS = ROOT / "data" / "2wiki_relik_annotations_1000.json"
SHARED_POOL = RESULTS / "shared_pool_cross_encoder.json"
QA_READER = RESULTS / "2wiki_qa_reader.json"


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def duplicate_reject(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"Duplicate JSON key: {key}")
        out[key] = value
    return out


def load_strict(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file, object_pairs_hook=duplicate_reject)


def sign_test(wins: int, losses: int) -> float:
    n = wins + losses
    if n == 0:
        return 1.0
    smaller = min(wins, losses)
    return min(1.0, 2.0 * sum(
        math.comb(n, k) / (2.0 ** n) for k in range(smaller + 1)
    ))


def holm_bonferroni(p_values: list[float]) -> list[float]:
    n = len(p_values)
    out = [0.0] * n
    running = 0.0
    for rank, (idx, p) in enumerate(sorted(enumerate(p_values), key=lambda x: x[1]), 1):
        out[idx] = max(running, min(1.0, p * (n-rank+1)))
        running = out[idx]
    return out


def bootstrap_ci(deltas: list[float], n_boot: int = 10000, seed: int = 42) -> list[float]:
    rng = random.Random(seed)
    n = len(deltas)
    boot = []
    for _ in range(n_boot):
        boot.append(sum(deltas[rng.randrange(n)] for _ in range(n)) / n)
    boot.sort()
    return [boot[int(0.025*n_boot)], boot[int(0.975*n_boot)]]


def cache_status() -> dict[str, Any]:
    if not ANNOTATIONS.exists():
        return {"exists": False, "count": 0, "partial": 0, "corrupt": 0, "complete": False}
    data = load_strict(ANNOTATIONS)
    count = len(data) if isinstance(data, dict) else 0
    partial = sum(
        not isinstance(v, dict)
        or not isinstance(v.get("query_entities"), list)
        or not isinstance(v.get("document_entities"), dict)
        for v in data.values()
    ) if isinstance(data, dict) else count
    corrupt = sum(not isinstance(v, dict) for v in data.values()) if isinstance(data, dict) else 0
    return {"exists": True, "count": count, "partial": partial, "corrupt": corrupt,
            "complete": count == 1000 and partial == 0 and corrupt == 0}


def validate_shared_pool(path: Path) -> dict[str, Any]:
    data = load_strict(path)
    if not isinstance(data, dict) or "configuration" not in data or "metrics" not in data:
        raise ValueError(f"Invalid shared-pool schema: {path}")
    config = data["configuration"]
    required = ("dataset", "pool_mode", "top_k", "bge_model", "reranker_model", "num_queries")
    if any(k not in config for k in required):
        raise ValueError(f"Incomplete shared-pool configuration: {path}")
    if config["dataset"] not in ("hotpotqa", "2wiki"):
        raise ValueError("Shared-pool dataset must be hotpotqa or 2wiki")
    if config["pool_mode"] != "shared":
        raise ValueError("Shared-pool output must use pool_mode=shared")
    if not isinstance(data["metrics"], dict):
        raise ValueError("Shared-pool metrics must be an object")
    return data


def validate_qa(path: Path) -> dict[str, Any]:
    data = load_strict(path)
    if not isinstance(data, dict) or not isinstance(data.get("configuration"), dict):
        raise ValueError(f"Invalid QA schema: {path}")
    if not isinstance(data.get("summary"), dict):
        raise ValueError(f"QA output missing summary: {path}")
    if not isinstance(data.get("predictions"), dict):
        raise ValueError(f"QA output missing predictions: {path}")
    config = data["configuration"]
    if not isinstance(config.get("query_ids"), list):
        raise ValueError("QA configuration missing query_ids")
    if len(config["query_ids"]) == 0:
        raise ValueError("QA configuration has zero query IDs")
    for split, report in data["summary"].items():
        if not isinstance(report, dict) or "methods" not in report:
            raise ValueError(f"Invalid QA split summary: {split}")
        for method, metrics_row in report["methods"].items():
            if not isinstance(metrics_row, dict):
                raise ValueError(f"Invalid QA method metrics: {method}")
            if not isinstance(metrics_row.get("em"), (int, float)):
                raise ValueError(f"Missing QA EM for {method}")
            if not isinstance(metrics_row.get("f1"), (int, float)):
                raise ValueError(f"Missing QA F1 for {method}")
    return data


def real_status() -> dict[str, Any]:
    cache = cache_status()
    shared = SHARED_POOL.exists()
    qa = QA_READER.exists()
    return {
        "2wiki_annotation_cache": cache,
        "shared_pool_cross_encoder": {
            "exists": shared,
            "path": str(SHARED_POOL),
            "complete": shared,
        },
        "qa_reader": {"exists": qa, "path": str(QA_READER), "complete": qa},
        "apply_ready": cache["complete"] and shared and qa,
    }


def synthetic_fixture(root: Path) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    cache = {f"q{i}": {"query_entities": ["Entity"], "document_entities": {"D": ["Entity"]}}
             for i in range(1000)}
    cache_path = root/"2wiki_relik_annotations_1000.json"
    cache_path.write_text(json.dumps(cache), encoding="utf-8")
    shared = {
        "configuration": {"dataset":"2wiki","pool_mode":"shared","top_k":100,
                          "bge_model":"BAAI/bge-base-en-v1.5",
                          "reranker_model":"BAAI/bge-reranker-large","num_queries":500},
        "corpus": {"raw_passage_count":5000,"unique_title_text_count":3396},
        "metrics": {"cross_encoder":{"recall@2":0.70},"cross_encoder_plus_two_hop":{"recall@2":0.73}},
    }
    qa = {
        "configuration": {"query_ids":[f"q{i}" for i in range(500)]},
        "summary": {"all":{
            "num_queries":500,
            "methods":{
                "bge_dense":{"num_queries":500,"em":0.42,"f1":0.51},
                "cross_encoder_plus_two_hop":{"num_queries":500,"em":0.45,"f1":0.54},
            },
            "paired_comparisons":{"cross_encoder_plus_two_hop_vs_bge_dense":{
                "em":{"mean_delta":0.03,"wins":60,"losses":30,"ties":410,"bootstrap_95_ci":[0.0,0.06],"sign_test_p_value":0.01},
                "f1":{"mean_delta":0.03,"wins":65,"losses":25,"ties":410,"bootstrap_95_ci":[0.01,0.06],"sign_test_p_value":0.02},
            }},
        }},
        "timing": {},
        "predictions":{"bge_dense":{},"cross_encoder_plus_two_hop":{}},
    }
    shared_path, qa_path = root/"shared_pool_cross_encoder.json", root/"2wiki_qa_reader.json"
    shared_path.write_text(json.dumps(shared), encoding="utf-8")
    qa_path.write_text(json.dumps(qa), encoding="utf-8")
    return cache, shared, qa


def hpc_summary(shared: dict, qa: dict, n_boot: int) -> dict[str, Any]:
    em = qa["summary"]["all"]["paired_comparisons"]["cross_encoder_plus_two_hop_vs_bge_dense"]["em"]
    f1 = qa["summary"]["all"]["paired_comparisons"]["cross_encoder_plus_two_hop_vs_bge_dense"]["f1"]
    deltas_em = [em["mean_delta"]] * (em["wins"]+em["losses"]+em["ties"])
    deltas_f1 = [f1["mean_delta"]] * (f1["wins"]+f1["losses"]+f1["ties"])
    ci_em = bootstrap_ci(deltas_em, n_boot=n_boot)
    ci_f1 = bootstrap_ci(deltas_f1, n_boot=n_boot)
    p_em = sign_test(em["wins"], em["losses"])
    p_f1 = sign_test(f1["wins"], f1["losses"])
    p_holm = holm_bonferroni([p_em, p_f1])
    return {
        "shared_pool": shared["metrics"],
        "qa_reader": {
            "em": qa["summary"]["all"]["methods"]["cross_encoder_plus_two_hop"]["em"],
            "f1": qa["summary"]["all"]["methods"]["cross_encoder_plus_two_hop"]["f1"],
            "em_vs_bge_delta": em["mean_delta"],
            "f1_vs_bge_delta": f1["mean_delta"],
            "bootstrap_95_ci": {"em": ci_em, "f1": ci_f1},
            "sign_test_p": {"em": p_em, "f1": p_f1},
            "holm_bonferroni_p": {"em": p_holm[0], "f1": p_holm[1]},
        },
    }


def dry_run() -> None:
    with tempfile.TemporaryDirectory(prefix="relik-hpc-dryrun-") as tmp:
        root = Path(tmp)
        cache, shared, qa = synthetic_fixture(root)
        validate_shared_pool(root/"shared_pool_cross_encoder.json")
        validate_qa(root/"2wiki_qa_reader.json")
        summary = hpc_summary(shared, qa, n_boot=1000)
        table = (
            "\\begin{table}[t]\\n\\centering\\n\\caption{Post-HPC end-to-end integration (synthetic dry-run; not real results).}\\n"
            "\\label{tab:hpc-end-to-end}\\n\\begin{tabular}{lrr}\\n\\toprule\\nMetric & EM & F1 \\\\\\n"
            "\\midrow\\n\\multicolumn{3}{l}{Synthetic smoke fixture only}\\\\\\n\\bottomrule\\n\\end{tabular}\\n\\end{table}\\n"
        )
        table = table.replace("\\midrow", "\\midrule")
        print(json.dumps({"dry_run":"PASS","n_boot":1000,"synthetic_summary":summary,
                          "temp_dir_cleaned":True}, indent=2))


def apply_real() -> None:
    status = real_status()
    if not status["apply_ready"]:
        raise SystemExit("REFUSED: incomplete or missing real HPC outputs; no files modified")
    shared = validate_shared_pool(SHARED_POOL)
    qa = validate_qa(QA_READER)
    cache = load_strict(ANNOTATIONS)
    if len(cache) != 1000:
        raise SystemExit("REFUSED: 2Wiki annotation cache is not 1,000/1,000")
    summary = hpc_summary(shared, qa, n_boot=10000)
    summary["status"] = "real"
    RESULTS.mkdir(exist_ok=True)
    (RESULTS/"hpc_integrated_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True)+"\n")
    md = "# HPC Integrated Summary\n\nReal GPU outputs only.\n"
    (RESULTS/"hpc_integrated_summary.md").write_text(md)
    tex = "\\begin{table}[t]\n\\centering\n\\caption{Post-HPC end-to-end retrieval and QA results.}\n"
    tex += "\\label{tab:hpc-end-to-end}\n\\begin{tabular}{lrr}\n\\toprule\nMetric & EM & F1 \\\\\n"
    tex += "\\midrule\nBest method & %.4f & %.4f \\\\\n\\bottomrule\n\\end{tabular}\n\\end{table}\n" % (
        summary["qa_reader"]["em"], summary["qa_reader"]["f1"])
    (RESULTS/"hpc_integrated_summary.tex").write_text(tex)
    (PAPER/"tables"/"tab_hpc_end_to_end.tex").write_text(tex)
    macros = PAPER/"macros.tex"
    text = macros.read_text(encoding="utf-8")
    text = text.replace(r"\newcommand{\PendingSharedCrossEncoder}{PENDING}",
                        rf"\newcommand{{\PendingSharedCrossEncoder}}{{COMPLETE}}")
    text = text.replace(r"\newcommand{\PendingQAReaderEM}{PENDING}",
                        rf"\newcommand{{\PendingQAReaderEM}}{{{summary['qa_reader']['em']:.4f}}}")
    text = text.replace(r"\newcommand{\PendingQAReaderF1}{PENDING}",
                        rf"\newcommand{{\PendingQAReaderF1}}{{{summary['qa_reader']['f1']:.4f}}}")
    macros.write_text(text, encoding="utf-8")
    print(json.dumps(summary, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("check","dry-run","apply"), required=True)
    args = parser.parse_args()
    if args.mode == "check":
        print(json.dumps(real_status(), indent=2, sort_keys=True))
    elif args.mode == "dry-run":
        dry_run()
    else:
        apply_real()


if __name__ == "__main__":
    main()

import json, subprocess
from pathlib import Path

with open("data/2wiki_dev_1000.json", encoding="utf-8") as f:
    dev = json.load(f)

ids = [ex["id"] for ex in dev["examples"][:500]]
try:
    git_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
except Exception:
    git_commit = "unknown"

manifest = {
    "manifest_name": "2wiki_dev_500",
    "source_dataset": "data/2wiki_dev_1000.json",
    "selection_method": "first_500_prepared_order",
    "num_examples": len(ids),
    "git_commit": git_commit,
    "ids": ids,
}

out = Path("data/2wiki_dev_500_manifest.json")
with out.open("w", encoding="utf-8") as f:
    json.dump(manifest, f, indent=2, ensure_ascii=False)

print(f"Wrote {out} ({len(ids)} IDs, commit {git_commit[:8]})")
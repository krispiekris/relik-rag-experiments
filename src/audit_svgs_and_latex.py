"""Offline visual and LaTeX structural auditor."""

from __future__ import annotations

import json
import math
import re
import shutil
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"


def parse_length(value):
    try:
        return float(str(value).replace("px", "").strip())
    except (TypeError, ValueError):
        return 0.0


def text_bbox(text):
    x = parse_length(text.get("x", "0"))
    y = parse_length(text.get("y", "0"))
    cls = text.get("class", "")
    size = 19.0 if "title" in cls else 15.0 if "label" in cls else 13.0 if "legend" in cls else 12.0
    transform = text.get("transform", "")
    if "rotate" in transform:
        w, h = max(8.0, len(text.text or "") * size * 0.55), size
        return (x - h / 2, y - w / 2, x + h / 2, y + w / 2)
    width = len(text.text or "") * size * 0.62
    anchor = text.get("text-anchor", "start")
    if anchor == "middle":
        left, right = x - width / 2, x + width / 2
    elif anchor == "end":
        left, right = x - width, x
    else:
        left, right = x, x + width
    return (left, y - size, right, y + 3)


def overlap(a, b):
    return not (a[2] + 2 <= b[0] or b[2] + 2 <= a[0] or a[3] + 2 <= b[1] or b[3] + 2 <= a[1])


def audit_svg(path: Path):
    issues = []
    root = ET.fromstring(path.read_text(encoding="utf-8"))
    view = root.get("viewBox")
    if not view:
        return [f"{path.name}: missing viewBox"]
    parts = [float(v) for v in view.split()]
    vx, vy, vw, vh = parts
    ns = {"s": "http://www.w3.org/2000/svg"}
    boxes = []
    for text in root.findall(".//s:text", ns):
        box = text_bbox(text)
        boxes.append((text.text or "", box))
        if box[0] < vx + 4 or box[1] < vy + 4 or box[2] > vx + vw - 4 or box[3] > vy + vh - 4:
            issues.append(f"{path.name}: clipped text {text.text!r}")
    for i, (label, box) in enumerate(boxes):
        for other, other_box in boxes[i + 1:]:
            if overlap(box, other_box):
                issues.append(f"{path.name}: text overlap {label!r} / {other!r}")
    numeric_tags = {"path", "line", "rect", "circle", "polyline"}
    numeric_attrs = ("x", "y", "x1", "y1", "x2", "y2", "cx", "cy", "r", "width", "height", "points")
    for element in root.iter():
        local = element.tag.rsplit("}", 1)[-1]
        if local not in numeric_tags:
            continue
        for attr in numeric_attrs:
            value = element.get(attr)
            if value is None:
                continue
            for token in re.split(r"[,\s]+", value.strip()):
                if not token:
                    continue
                try:
                    number = float(token)
                except ValueError:
                    continue
                if not math.isfinite(number):
                    issues.append(f"{path.name}: non-finite {local}.{attr}")
    return issues


def audit_latex(path: Path):
    issues = []
    text = path.read_text(encoding="utf-8")
    depth = 0
    for index, char in enumerate(text):
        if char in "{}":
            backslashes = 0
            cursor = index - 1
            while cursor >= 0 and text[cursor] == "\\":
                backslashes += 1
                cursor -= 1
            if backslashes % 2:
                continue
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth < 0:
                issues.append(f"{path.name}: negative brace depth")
    if depth != 0:
        issues.append(f"{path.name}: unbalanced braces")
    code = "\n".join(re.sub(r"(?<!\\)%.*", "", line) for line in text.splitlines())
    stack = []
    for match in re.finditer(r"\\(begin|end)\{([^}]+)\}", code):
        action, environment = match.groups()
        if action == "begin":
            stack.append(environment)
        elif not stack or stack.pop() != environment:
            issues.append(f"{path.name}: mismatched begin/end environment {environment}")
    if stack:
        issues.append(f"{path.name}: unclosed environments {', '.join(stack)}")

    pattern = re.compile(
        r"\\begin\{(tabular|longtable)\}(?:\[[^\]]+\])?"
        r"\{((?:[^{}]|\{[^{}]*\})*)\}(.*?)\\end\{\1\}",
        re.S,
    )
    for environment, column_spec, body in pattern.findall(code):
        normalized_spec = re.sub(r"@\{[^{}]*\}", "", column_spec)
        columns = re.findall(
            r"(?:[lcr]|[pmb]\s*\{[^{}]*\})", normalized_spec
        )
        if not columns:
            issues.append(f"{path.name}: cannot determine {environment} column count")
            continue
        for line in body.splitlines():
            row = line.strip()
            if "&" not in row:
                continue
            cells = len(re.findall(r"(?<!\\)&", row)) + 1
            if cells != len(columns):
                issues.append(
                    f"{path.name}: {environment} row has {cells} cells; "
                    f"column spec has {len(columns)}"
                )
    return issues


def main():
    issues = []
    svg_files = sorted((PAPER / "figures").glob("*.svg"))
    for svg in svg_files:
        issues.extend(audit_svg(svg))
    tex_files = sorted(PAPER.glob("*.tex")) + sorted((PAPER / "tables").glob("*.tex")) + sorted((PAPER / "figures").glob("*.tex"))
    for tex in tex_files:
        issues.extend(audit_latex(tex))

    source_text = "\n".join(
        (PAPER / name).read_text(encoding="utf-8")
        for name in ("main.tex", "appendix.tex")
    )
    label_names = set(re.findall(r"\\label\{([^}]+)\}", source_text))
    ref_names = set(re.findall(r"\\(?:ref|pageref)\{([^}]+)\}", source_text))
    for ref_name in sorted(ref_names - label_names):
        issues.append(f"paper source: unresolved \\\\ref {{{ref_name}}}")

    manifest_path = PAPER / "paper_metrics_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    macros_text = (PAPER / "macros.tex").read_text(encoding="utf-8") if (PAPER / "macros.tex").exists() else ""
    paper_source = "\n".join(
        (PAPER / name).read_text(encoding="utf-8")
        for name in ("main.tex", "appendix.tex")
    )
    used_macros = set(re.findall(r"\\([A-Za-z][A-Za-z0-9]*)", paper_source))
    defined_macros = set(re.findall(r"\\newcommand\{\\([A-Za-z][A-Za-z0-9]*)\}", macros_text))
    stale = sorted(defined_macros - set(manifest))
    ignored_macros = {
        "documentclass", "usepackage", "input", "begin", "end", "title", "author", "maketitle",
        "textsc", "texttt", "emph", "operatorname", "section", "paragraph",
        "appendix", "caption", "bibliography", "includegraphics", "toprule",
        "midrule", "bottomrule", "multicolumn", "pgfplotsset", "beta",
        "label", "Require", "Ensure", "State", "For", "EndFor", "Return",
        "centering", "small", "endhead", "endfirsthead", "gets", "in",
        "land", "notin", "cdot", "ldots", "linewidth", "mathrm",
        "gamma", "scriptsize", "subsection", "bibliographystyle", "date",
        "item", "mathbf", "vee", "lor", "bar", "log", "ref",
        "alpha",
    }
    undefined = sorted(
        macro for macro in used_macros
        if macro not in defined_macros and macro not in ignored_macros
    )
    unmanifested_used = sorted((used_macros & defined_macros) - set(manifest))
    if stale:
        issues.extend([f"macros.tex: stale macro {name}" for name in stale])
    if undefined:
        issues.extend([f"paper source: undefined custom macro {name}" for name in undefined])
    if unmanifested_used:
        issues.extend([
            f"paper source: used macro {name} has no manifest entry"
            for name in unmanifested_used
        ])

    compiler = shutil.which("pdflatex") or shutil.which("tectonic")
    compile_status = "not-installed"
    if compiler:
        proc = subprocess.run([compiler, "-halt-on-error", "-output-directory=/tmp",
                               str(PAPER / "main.tex")], cwd=PAPER, text=True, capture_output=True)
        compile_status = "PASS" if proc.returncode == 0 else "FAIL"
        if proc.returncode:
            issues.append("LaTeX dry-run compile returned errors")

    report = {
        "svg_count": len(svg_files),
        "tex_count": len(tex_files),
        "issues": issues,
        "issue_count": len(issues),
        "overlap_count": sum("text overlap" in issue for issue in issues),
        "clipping_count": sum("clipped text" in issue for issue in issues),
        "compiler": compile_status,
        "macro_count": len(defined_macros),
    }
    (ROOT / "results/svg_latex_audit.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    if issues:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

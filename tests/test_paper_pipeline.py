import json
import re
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class PaperPipelineTests(unittest.TestCase):
    def test_all_svg_files_are_well_formed(self):
        svgs = sorted((ROOT / "paper" / "figures").glob("*.svg"))
        self.assertGreaterEqual(len(svgs), 6)
        for path in svgs:
            ET.fromstring(path.read_text(encoding="utf-8"))

    def test_all_figure_tex_balances_braces_and_environments(self):
        for path in sorted((ROOT / "paper" / "figures").glob("*.tex")):
            text = path.read_text(encoding="utf-8")
            depth = 0
            for char in text:
                if char == "{":
                    depth += 1
                elif char == "}":
                    depth -= 1
                self.assertGreaterEqual(depth, 0, path)
            self.assertEqual(depth, 0, path)
            self.assertEqual(text.count(r"\begin{"), text.count(r"\end{"), path)

    def test_all_paper_tex_passes_structural_audit(self):
        from src.audit_svgs_and_latex import audit_latex

        paths = (
            sorted((ROOT / "paper").glob("*.tex"))
            + sorted((ROOT / "paper" / "tables").glob("*.tex"))
            + sorted((ROOT / "paper" / "figures").glob("*.tex"))
        )
        self.assertIn(ROOT / "paper" / "appendix.tex", paths)
        for path in paths:
            self.assertEqual([], audit_latex(path), path)

    def test_macro_resolution_and_manifest(self):
        main = (ROOT / "paper" / "main.tex").read_text(encoding="utf-8")
        appendix = (ROOT / "paper" / "appendix.tex").read_text(encoding="utf-8")
        macros = (ROOT / "paper" / "macros.tex").read_text(encoding="utf-8")
        refs = set(re.findall(r"\\([A-Za-z][A-Za-z0-9]*)", main + appendix))
        def_names = re.findall(r"\\newcommand\{\\([A-Za-z][A-Za-z0-9]*)\}", macros)
        defs = set(def_names)
        ignored = {"begin", "end", "documentclass", "usepackage", "input", "bibliography",
                   "textsc", "texttt", "emph", "operatorname", "caption", "section",
                   "paragraph", "appendix", "title", "author", "maketitle", "beta",
                   "pgfplotsset", "label", "Require", "Ensure", "State", "For",
                   "EndFor", "Return", "toprule", "midrule", "bottomrule",
                   "centering", "small", "endhead", "endfirsthead", "gets", "in",
                   "land", "notin", "cdot", "ldots", "linewidth", "mathrm"}
        ignored.update({"gamma", "scriptsize", "subsection", "bibliographystyle",
                        "date", "item", "mathbf", "vee", "lor", "bar", "log",
                        "ref", "includegraphics", "alpha"})
        undefined = sorted(refs - defs - ignored)
        self.assertEqual([], undefined)
        manifest = json.loads((ROOT / "paper" / "paper_metrics_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(len(def_names), len(defs))
        self.assertEqual(defs, set(manifest))
        self.assertGreater(len(manifest), 20)

    def test_appendix_contains_all_taxonomy_ids_and_case_triggers(self):
        appendix = (ROOT / "paper" / "appendix.tex").read_text(encoding="utf-8")
        diagnostics = json.loads(
            (ROOT / "results" / "two_hop_diagnostics.json").read_text(encoding="utf-8")
        )
        for taxonomy in diagnostics["taxonomies"].values():
            groups = (
                taxonomy["records"],
                taxonomy["full_imperfect_taxonomy"]["records"],
            )
            for group in groups:
                for ids in group.values():
                    for qid in ids:
                        self.assertIn(rf"\texttt{{{qid}}}", appendix)
        for split_cases in diagnostics["case_studies"].values():
            for case in split_cases:
                trigger = case.get("triggering_entity")
                if trigger:
                    self.assertIn(trigger, appendix)

    def test_explorer_embeds_both_datasets(self):
        html = (ROOT / "results" / "explorer.html").read_text(encoding="utf-8")
        self.assertIn('"dataset":"HotpotQA"', html)
        self.assertIn('"dataset":"2Wiki"', html)
        self.assertIn("Bipartite", html)


if __name__ == "__main__":
    unittest.main()

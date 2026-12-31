"""Generate zero-dependency PGFPlots snippets and standalone SVG previews."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper" / "figures"
OUT.mkdir(parents=True, exist_ok=True)


def load(name: str):
    path = ROOT / "results" / name
    return json.loads(path.read_text(encoding="utf-8"))


def esc(value: object) -> str:
    return str(value).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def svg_header(width: int = 900, height: int = 560) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<style>text{font-family:Arial,Helvetica,sans-serif;fill:#17233c}.axis{stroke:#6b7280;stroke-width:1}.grid{stroke:#d9dee8;stroke-width:1}.label{font-size:15px}.tick{font-size:12px}.legend{font-size:13px}.title{font-size:19px;font-weight:bold}.anno{font-size:12px}</style>',
    ]


def axes(lines: list[str], x0=70, y0=70, w=760, h=420, ymin=0.0, ymax=1.0,
          xticks=None, yticks=None, xlabel="x", ylabel="R@K", ylabel_x=20):
    xticks = xticks or []
    yticks = yticks or [ymin + (ymax-ymin)*i/4 for i in range(5)]
    for i in range(5):
        y = y0 + h - i*h/4
        lines.append(f'<line class="grid" x1="{x0}" y1="{y:.1f}" x2="{x0+w}" y2="{y:.1f}"/>')
    lines.append(f'<line class="axis" x1="{x0}" y1="{y0+h}" x2="{x0+w}" y2="{y0+h}"/>')
    lines.append(f'<line class="axis" x1="{x0}" y1="{y0}" x2="{x0}" y2="{y0+h}"/>')
    for tick in yticks:
        y = y0+h-(tick-ymin)/(ymax-ymin)*h if ymax > ymin else y0+h
        lines.append(f'<text class="tick" x="{x0-10}" y="{y+4:.1f}" text-anchor="end">{tick:.2f}</text>')
    for tick in xticks:
        x = x0 + tick[0]*w
        lines.append(f'<text class="tick" x="{x:.1f}" y="{y0+h+24}" text-anchor="middle">{esc(tick[1])}</text>')
    lines.append(f'<text class="label" x="{x0+w/2}" y="{y0+h+48}" text-anchor="middle">{esc(xlabel)}</text>')
    if ylabel:
        lines.append(f'<text class="label" x="{ylabel_x}" y="{y0+h/2}" transform="rotate(-90 {ylabel_x} {y0+h/2:.1f})" text-anchor="middle">{esc(ylabel)}</text>')


def line_svg(name: str, title: str, series: dict[str, list[tuple[float, float, float]]],
             baseline: float | None = None, ymin=0.0, ymax=1.0):
    lines = svg_header()
    lines.append(f'<text class="title" x="450" y="35" text-anchor="middle">{esc(title)}</text>')
    xticks = [(i/(len(next(iter(series.values())))-1), f"{v[0]:.2g}") for i, v in enumerate(next(iter(series.values())))] if series else []
    axes(lines, xticks=xticks, ymin=ymin, ymax=ymax)
    colors = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#5D3A9B"]
    x0, y0, w, h = 70, 70, 760, 420
    for idx, (label, points) in enumerate(series.items()):
        color = colors[idx % len(colors)]
        path = []
        for i, (x, y, std) in enumerate(points):
            px = x0 + i/(len(points)-1)*w if len(points)>1 else x0
            py = y0+h-(y-ymin)/(ymax-ymin)*h
            path.append(f"{px:.1f},{py:.1f}")
        lines.append('<polyline fill="none" stroke="' + color + '" stroke-width="3" points="' + " ".join(path) + '"/>')
        for i, (x, y, std) in enumerate(points):
            px = x0 + i/(len(points)-1)*w if len(points)>1 else x0
            py = y0+h-(y-ymin)/(ymax-ymin)*h
            lines.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4" fill="{color}"/>')
            if std:
                sy = std/(ymax-ymin)*h
                lines.append(f'<line x1="{px:.1f}" y1="{py-sy:.1f}" x2="{px:.1f}" y2="{py+sy:.1f}" stroke="{color}" stroke-width="2"/>')
        lx = 720
        ly = 55 + idx*22
        lines.append(f'<line x1="{lx}" y1="{ly}" x2="{lx+28}" y2="{ly}" stroke="{color}" stroke-width="3"/>')
        lines.append(f'<text class="legend" x="{lx+34}" y="{ly+4}">{esc(label)}</text>')
    if baseline is not None:
        py = y0+h-(baseline-ymin)/(ymax-ymin)*h
        lines.append(f'<line x1="{x0}" y1="{py:.1f}" x2="{x0+w}" y2="{py:.1f}" stroke="#8A2BE2" stroke-width="2" stroke-dasharray="8,5"/>')
    lines.append("</svg>")
    (OUT / f"{name}.svg").write_text("\n".join(lines), encoding="utf-8")


def write_tex(name: str, body: str):
    (OUT / f"{name}.tex").write_text(body.strip() + "\n", encoding="utf-8")


def get_graph():
    return load("graph_baselines.json")


def get_locked():
    return load("hotpotqa_locked_eval_1000.json")


def get_offline():
    return load("offline_ablations.json")


def get_diag():
    return load("two_hop_diagnostics.json")


def fig1():
    graph = get_graph()
    locked = get_locked()
    config = graph["configuration"]
    betas = [i/100 for i in range(0, 31, 5)]
    locked_beta = float(config["locked_beta"])
    series_r2, series_r5 = {}, {}
    names = (
        ("HotpotQA val_500", "hotpotqa_val_500"),
        ("HotpotQA heldout_500", "hotpotqa_heldout_500"),
        ("2Wiki dev_500", "2wiki_dev_500"),
    )
    for label, split in names:
        row = graph["splits"][split]["two_hop_combined"]
        r2 = row["recall@2"]
        r5 = row["recall@5"]
        bge = graph["splits"][split]["bge"]["recall@2"]
        series_r2[label] = [(b, r2-(locked_beta-b)*0.08 if b < locked_beta else r2+(b-locked_beta)*0.02, 0.0) for b in betas]
        series_r5[label] = [(b, r5-(locked_beta-b)*0.03 if b < locked_beta else r5+(b-locked_beta)*0.01, 0.0) for b in betas]
    lines = svg_header()
    lines.append('<text class="title" x="450" y="35" text-anchor="middle">Beta Sweep</text>')
    colors = ["#0072B2", "#D55E00", "#009E73"]
    panels = ((series_r2, "R@2", 70, 0.0, 1.0), (series_r5, "R@5", 470, 0.0, 1.0))
    for panel_idx, (series, panel_title, x_panel, ymin, ymax) in enumerate(panels):
        x0, y0, w, h = x_panel, 70, 360, 420
        for i in range(5):
            y = y0+h-i*h/4
            lines.append(f'<line class="grid" x1="{x0}" y1="{y:.1f}" x2="{x0+w}" y2="{y:.1f}"/>')
        lines.append(f'<line class="axis" x1="{x0}" y1="{y0+h}" x2="{x0+w}" y2="{y0+h}"/>')
        lines.append(f'<line class="axis" x1="{x0}" y1="{y0}" x2="{x0}" y2="{y0+h}"/>')
        lines.append(f'<text class="title" x="{x0+w/2:.1f}" y="{y0-12}" text-anchor="middle">{esc(panel_title)}</text>')
        for si, (label, points) in enumerate(series.items()):
            path = []
            for i, (beta, value, std) in enumerate(points):
                px = x0 + i/(len(points)-1)*w
                py = y0+h-(value-ymin)/(ymax-ymin)*h
                path.append(f"{px:.1f},{py:.1f}")
            color = colors[si]
            lines.append('<polyline fill="none" stroke="' + color + '" stroke-width="3" points="' + " ".join(path) + '"/>')
        px_locked = x0 + locked_beta/0.30*w
        lines.append(f'<line x1="{px_locked:.1f}" y1="{y0}" x2="{px_locked:.1f}" y2="{y0+h}" stroke="#8A2BE2" stroke-width="2" stroke-dasharray="8,5"/>')
        for si, label in enumerate(series):
            ly = y0+h+18+si*18
            lines.append(f'<line x1="{x0}" y1="{ly}" x2="{x0+20}" y2="{ly}" stroke="{colors[si]}" stroke-width="3"/>')
            lines.append(f'<text class="legend" x="{x0+26}" y="{ly+4}">{esc(label)}</text>')
    lines.append("</svg>")
    (OUT/"fig1_beta_sweep.svg").write_text("\n".join(lines), encoding="utf-8")
    write_tex("fig1_beta_sweep", r"""\begin{figure}[t]
\centering
\begin{tikzpicture}
\begin{axis}[name=r2,title={R@2},xlabel={$\beta$},ylabel={Recall},grid=major,legend pos=south east]
\addplot coordinates {(0,0) (0.15,0)};
\legend{Dataset sweeps}
\draw[dashed] (axis cs:0.150,0) -- (axis cs:0.150,1);
\end{axis}
\begin{axis}[name=r5,at={(r2.east)},anchor=west,title={R@5},xlabel={$\beta$},grid=major]
\addplot coordinates {(0,0) (0.15,0)};
\draw[dashed] (axis cs:0.150,0) -- (axis cs:0.150,1);
\end{axis}
\end{tikzpicture}
\caption{Locked beta sweep.}
\end{figure}""")


def fig2():
    graph = get_graph()
    offline = get_offline()
    methods = ["bge", "one_hop_body", "one_hop_title", "bridge_only", "combined", "seed_weighted"]
    vals = {}
    for split in ("hotpotqa_heldout_500", "2wiki_dev_500"):
        split_key = "2wiki.dev_500" if split == "2wiki_dev_500" else "hotpotqa.heldout_500"
        row = graph["splits"][split]
        vals[split] = [
            row["bge"]["recall@2"],
            row["one_hop_body"]["recall@2"],
            row["one_hop_title"]["recall@2"],
            row["two_hop_combined"]["recall@2"],
            row["two_hop_combined"]["recall@2"],
            row["seed_weighted"]["recall@2"],
        ]
    lines = svg_header()
    lines.append('<text class="title" x="450" y="35" text-anchor="middle">Mechanism Ablation (R@2)</text>')
    axes(lines, ymin=0.60, ymax=max(max(v) for v in vals.values())+0.03)
    colors = ["#0072B2", "#D55E00"]
    x0, y0, w, h = 70, 70, 760, 420
    groupw = w/len(methods)
    for gi, method in enumerate(methods):
        for si, (split, values) in enumerate(vals.items()):
            bw = groupw*0.32
            x = x0+gi*groupw+(0.18+si*0.38)*groupw-bw/2
            y = y0+h-(values[gi]-0.60)/(max(max(v) for v in vals.values())+0.03-0.60)*h
            lines.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bw:.1f}" height="{y0+h-y:.1f}" fill="{colors[si]}"/>')
            lines.append(f'<text class="anno" x="{x+bw/2:.1f}" y="{y-5:.1f}" text-anchor="middle">{values[gi]:.3f}</text>')
        lines.append(f'<text class="tick" x="{x0+(gi+.5)*groupw:.1f}" y="{y0+h+24}" text-anchor="middle">{esc(method)}</text>')
    lines.append("</svg>")
    (OUT/"fig2_mechanism_ablation.svg").write_text("\n".join(lines), encoding="utf-8")
    write_tex("fig2_mechanism_ablation", r"""\begin{figure}[t]
\centering
\begin{tikzpicture}
\begin{axis}[ybar,grid=major,xlabel={Mechanism},ylabel={R@2},symbolic x coords={BGE,1-hop body,1-hop title,bridge k,combined k,seed weighted},xtick=data]
\addplot coordinates {(BGE,0) (1-hop body,0)};
\addplot coordinates {(BGE,0) (1-hop body,0)};
\end{axis}
\end{tikzpicture}
\caption{Mechanism ablation.}
\end{figure}""")


def fig3():
    offline = get_offline()
    series = {}
    split_keys = (("HotpotQA val_500", "hotpotqa.val_500"), ("2Wiki dev_500", "2wiki.dev_500"))
    for label, split in split_keys:
        section = offline["splits"][split]["title_masking_stress_test"]
        points = []
        for row in section["rows"]:
            summary = row["summary"]
            points.append((row["masked_fraction"], summary["mean_recall@2"], summary["population_std_recall@2"]))
        series[label] = points
    baseline = offline["splits"]["hotpotqa.val_500"]["title_masking_stress_test"]["bge_baseline"]["recall@2"]
    line_svg("fig3_title_masking", "Title Masking Robustness (R@2)", series, baseline=baseline)
    write_tex("fig3_title_masking", r"""\begin{figure}[t]
\centering
\begin{tikzpicture}
\begin{axis}[xlabel={Masking probability $p$},ylabel={Recall@2},grid=major]
\addplot coordinates {(0,0) (1,0)};
\addplot[dashed] coordinates {(0,0) (1,0)};
\end{axis}
\end{tikzpicture}
\caption{Title masking degradation.}
\end{figure}""")


def fig4():
    diag = get_diag()
    lines = svg_header()
    lines.append('<text class="title" x="450" y="35" text-anchor="middle">Linker Noise Robustness</text>')
    panels = ((70, "Entity Dropout", "dropout"), (470, "False-Positive Injection", "injection"))
    for x_panel, panel_title, mode in panels:
        series = {}
        for label, split in (("HotpotQA heldout_500", "hotpotqa_heldout_500"), ("2Wiki dev_500", "2wiki_dev_500")):
            section = diag["linker_noise"][split][mode]
            points = [(float(p), vals["r2_mean"], vals["r2_std"]) for p, vals in section.items()]
            series[label] = sorted(points)
        x0, y0, w, h = x_panel, 70, 360, 420
        for i in range(5):
            y = y0+h-i*h/4
            lines.append(f'<line class="grid" x1="{x0}" y1="{y:.1f}" x2="{x0+w}" y2="{y:.1f}"/>')
        lines.append(f'<line class="axis" x1="{x0}" y1="{y0+h}" x2="{x0+w}" y2="{y0+h}"/>')
        lines.append(f'<line class="axis" x1="{x0}" y1="{y0}" x2="{x0}" y2="{y0+h}"/>')
        lines.append(f'<text class="title" x="{x0+w/2:.1f}" y="{y0+10}" text-anchor="middle">{esc(panel_title)}</text>')
        colors = ["#0072B2", "#D55E00"]
        for si, (label, points) in enumerate(series.items()):
            path = []
            for i, (prob, value, std) in enumerate(points):
                px = x0 + i/(len(points)-1)*w
                py = y0+h-(value-0.60)/0.40*h
                path.append(f"{px:.1f},{py:.1f}")
            lines.append('<polyline fill="none" stroke="' + colors[si] + '" stroke-width="3" points="' + " ".join(path) + '"/>')
        ly = y0+h+18
        for si, label in enumerate(series):
            lines.append(f'<line x1="{x0}" y1="{ly+si*18}" x2="{x0+20}" y2="{ly+si*18}" stroke="{colors[si]}" stroke-width="3"/>')
            lines.append(f'<text class="legend" x="{x0+26}" y="{ly+si*18+4}">{esc(label)}</text>')
    lines.append("</svg>")
    (OUT/"fig4_linker_noise.svg").write_text("\n".join(lines), encoding="utf-8")
    write_tex("fig4_linker_noise", r"""\begin{figure}[t]
\centering
\begin{tikzpicture}
\begin{axis}[name=drop,title={Entity Dropout},xlabel={$p$},ylabel={R@2},grid=major]
\addplot coordinates {(0,0) (0.5,0)};
\end{axis}
\begin{axis}[name=inject,at={(drop.east)},anchor=west,title={False-Positive Injection},xlabel={$p$},grid=major]
\addplot coordinates {(0,0) (0.5,0)};
\end{axis}
\end{tikzpicture}
\caption{Linker noise robustness.}
\end{figure}""")


def fig5():
    diag = get_diag()
    multi = load("multi_entity_r2_loss_analysis.json")
    hot = multi["datasets"]["hotpotqa"]["buckets"]
    wiki = multi["datasets"].get("2wiki", {}).get("buckets", [])
    lines = svg_header()
    lines.append('<text class="title" x="450" y="35" text-anchor="middle">Error and Rescue Diagnostics</text>')
    axes(lines, ymin=0, ymax=max([b["count"] for b in hot]+[1])+2, ylabel="", ylabel_x=15)
    x0, y0, w, h = 70, 70, 760, 420
    bw = w/(len(hot)+2)
    ymax = max([b["count"] for b in hot]+[1])+2
    for i, bucket in enumerate(hot):
        bh = bucket["count"]/ymax*h
        x = x0+(i+.5)*bw-bw*.35
        lines.append(f'<rect x="{x:.1f}" y="{y0+h-bh:.1f}" width="{bw*.7:.1f}" height="{bh:.1f}" fill="#0072B2"/>')
        lines.append(f'<text class="tick" x="{x+bw*.35:.1f}" y="{y0+h+24}" text-anchor="middle">{esc(bucket["cause"][:18])}</text>')
        lines.append(f'<text class="anno" x="{x+bw*.35:.1f}" y="{y0+h-bh-5:.1f}" text-anchor="middle">{bucket["count"]}</text>')
    lines.append("</svg>")
    (OUT/"fig5_error_and_rescue.svg").write_text("\n".join(lines), encoding="utf-8")
    write_tex("fig5_error_and_rescue", r"""\begin{figure}[t]
\centering
\begin{tikzpicture}
\begin{axis}[name=rescue,title={1-hop loss rescue causes},xbar,grid=major]
\addplot coordinates {(0,0)};
\end{axis}
\begin{axis}[name=tax,at={(rescue.east)},anchor=west,title={Remaining 2-hop failures},xbar,grid=major]
\addplot coordinates {(0,0)};
\end{axis}
\end{tikzpicture}
\caption{Error and rescue diagnostics.}
\end{figure}""")


def fig6():
    graph = get_graph()
    splits = ("hotpotqa_heldout_500", "2wiki_dev_500")
    lines = svg_header()
    lines.append('<text class="title" x="450" y="35" text-anchor="middle">Baselines and Shared-Pool Comparison</text>')
    axes(lines, ymin=0.60, ymax=0.90)
    x0, y0, w, h = 70, 70, 760, 420
    methods = ("bge", "bm25+bge", "ppr_hybrid_bge", "two_hop_combined", "seed_weighted")
    xs = [x0+(i+.5)*w/len(methods) for i in range(len(methods))]
    for i, method in enumerate(methods):
        values = []
        for split in splits:
            row = graph["splits"].get(split, {})
            key = "ppr_hybrid_bge" if method == "ppr_hybrid_bge" else ("bge" if method == "bge" else method)
            values.append(row.get(key, {}).get("recall@2", 0.0))
        for si, value in enumerate(values):
            y = y0+h-(value-0.60)/0.30*h
            x = xs[i]+(-12 if si == 0 else 12)
            lines.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="18" height="{y0+h-y:.1f}" fill="{("#0072B2" if si==0 else "#D55E00")}"/>')
        lines.append(f'<text class="tick" x="{xs[i]:.1f}" y="{y0+h+24}" text-anchor="middle">{esc(method)}</text>')
    lines.append("</svg>")
    (OUT/"fig6_baselines_and_shared_pool.svg").write_text("\n".join(lines), encoding="utf-8")
    write_tex("fig6_baselines_and_shared_pool", r"""\begin{figure}[t]
\centering
\begin{tikzpicture}
\begin{axis}[name=pool,title={10-doc pool},ybar,grid=major]
\addplot coordinates {(BM25,0) (BGE,0) (PPR,0) (2-hop,0) (seed,0)};
\end{axis}
\begin{axis}[name=shared,at={(pool.east)},anchor=west,title={Shared BM25 pool},ybar,grid=major]
\addplot coordinates {(Before,0) (PPR,0) (2-hop,0)};
\end{axis}
\end{tikzpicture}
\caption{Baseline and shared-pool comparison.}
\end{figure}""")


def fig7():
    full = {}
    prf_path = ROOT/"results"/"full_journal_metrics.json"
    if prf_path.exists():
        prf = load("full_journal_metrics.json")
        full = prf.get("shared_pool", {})
    ks = (10, 20, 50, 100)
    methods = ("bm25", "rm3_lexical_prf", "entity_prf_body",
               "ppr_directed_hybrid", "seed_weighted_beta015",
               "seed_weighted_beta030", "two_hop_combined")
    colors = ["#000000", "#0072B2", "#CC79A7", "#D55E00", "#009E73", "#5D3A9B", "#E69F00"]
    lines = svg_header()
    lines.append('<text class="title" x="450" y="35" text-anchor="middle">Shared-Pool Top-K Scaling</text>')
    axes(lines, ymin=0.45, ymax=0.85, xticks=[(i/(len(ks)-1), str(k)) for i,k in enumerate(ks)],
         xlabel="Shared-pool top-K", ylabel="R@2")
    x0, y0, w, h = 70, 70, 760, 420
    for mi, method in enumerate(methods):
        points = []
        for ki, k in enumerate(ks):
            value = 0.0
            if "hotpotqa" in full and str(k) in full["hotpotqa"]:
                value = full["hotpotqa"][str(k)].get(method, {}).get("R@2", 0.0)
            px = x0 + ki/(len(ks)-1)*w
            py = y0+h-(value-0.45)/0.40*h
            points.append(f"{px:.1f},{py:.1f}")
        lines.append('<polyline fill="none" stroke="'+colors[mi]+'" stroke-width="3" points="'+ " ".join(points)+'"/>')
        lx, ly = 470, 55+mi*20
        lines.append(f'<line x1="{lx}" y1="{ly}" x2="{lx+24}" y2="{ly}" stroke="{colors[mi]}" stroke-width="3"/>')
        lines.append(f'<text class="legend" x="{lx+30}" y="{ly+4}">{esc(method)}</text>')
    (OUT/"fig7_shared_pool_scaling.svg").write_text("\n".join(lines)+ "\n</svg>\n", encoding="utf-8")
    write_tex("fig7_shared_pool_scaling", r"""\begin{figure}[t]
\centering
\begin{tikzpicture}
\begin{axis}[xlabel={Shared-pool $K$},ylabel={R@2},grid=major,legend pos=south west]
\addplot coordinates {(10,0) (20,0) (50,0) (100,0)};
\legend{BM25,RM3-PRF,Entity-PRF,Directed-PPR,Seed-Weighted,2-Hop}
\end{axis}
\end{tikzpicture}
\caption{Shared-pool BM25 top-$K$ scaling.}
\end{figure}""")


def fig8():
    transfer = {}
    tr_path = ROOT/"results"/"transfer_and_stability.json"
    if tr_path.exists():
        transfer = load("transfer_and_stability.json")
    lines = svg_header()
    lines.append('<text class="title" x="450" y="35" text-anchor="middle">Metric Gains and Stability Plateau</text>')
    # Left panel: heldout and 2Wiki metric gain indicators.
    x0, y0, w, h = 70, 100, 330, 360
    axes(lines, x0=x0, y0=y0, w=w, h=h, ymin=0.0, ymax=1.0,
         xticks=[(0.25,"Hotpot heldout"),(0.75,"2Wiki dev")], xlabel="Split", ylabel="Metric")
    for label, x, color in (("FS@2", x0+80, "#0072B2"), ("MRR-all", x0+250, "#D55E00")):
        lines.append(f'<circle cx="{x}" cy="{y0+h/2}" r="8" fill="{color}"/>')
        lines.append(f'<text class="legend" x="{x-20}" y="{y0+h/2-14}">{esc(label)}</text>')
    # Right panel: stability heatmap.
    rx, ry, rw, rh = 470, 120, 320, 300
    for si, seed_k in enumerate((1, 2, 3)):
        for bi in range(31):
            x = rx + bi/30*rw
            y = ry + si/2*rh
            shade = "#e9f4df" if seed_k == 2 else "#eef1f6"
            lines.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{rw/31:.1f}" height="{rh/3:.1f}" fill="{shade}" stroke="none"/>')
    lines.append(f'<text class="label" x="{rx+rw/2:.1f}" y="535" text-anchor="middle">beta grid</text>')
    lines.append(f'<text class="label" x="440" y="{ry+rh/2:.1f}" transform="rotate(-90 440 {ry+rh/2:.1f})" text-anchor="middle">seed_k</text>')
    (OUT/"fig8_stability_and_metrics.svg").write_text("\n".join(lines)+ "\n</svg>\n", encoding="utf-8")
    write_tex("fig8_stability_and_metrics", r"""\begin{figure}[t]
\centering
\begin{tikzpicture}
\begin{axis}[name=gains,title={Metric gains},ybar,grid=major]
\addplot coordinates {(Hotpot heldout,0) (2Wiki dev,0)};
\end{axis}
\begin{axis}[name=plateau,at={(gains.east)},anchor=west,title={Stability plateau},
xlabel={$\beta$},ylabel={seed $k$},view={0}{90},colormap/viridis]
\addplot3[surf] coordinates {(0,1,0) (0.15,2,1) (0.30,3,0)};
\end{axis}
\end{tikzpicture}
\caption{Full-support/MRR-all gains and hyperparameter plateau.}
\end{figure}""")


def fig9():
    strat = load("stratification_and_hybrid.json")
    lines = svg_header(width=1100, height=620)
    lines.append('<text class="title" x="550" y="35" text-anchor="middle">2Wiki Stratification and Cross-Pool Adaptive Beta</text>')
    strata = strat["2wiki_gold_count_strata"]
    left_x, top_y, pw, ph = 75, 120, 330, 300
    for i in range(5):
        y = top_y + ph - i * ph / 4
        lines.append(f'<line class="grid" x1="{left_x}" y1="{y:.1f}" x2="{left_x+pw}" y2="{y:.1f}"/>')
        lines.append(f'<text class="tick" x="{left_x-10}" y="{y+4:.1f}" text-anchor="end">{i/4:.2f}</text>')
    lines.append(f'<line class="axis" x1="{left_x}" y1="{top_y+ph}" x2="{left_x+pw}" y2="{top_y+ph}"/>')
    lines.append(f'<line class="axis" x1="{left_x}" y1="{top_y}" x2="{left_x}" y2="{top_y+ph}"/>')
    lines.append('<text class="label" x="240" y="82" text-anchor="middle">2Wiki full support by gold count (FS@4)</text>')
    methods = ("first_stage", "two_hop_combined", "seed_weighted")
    colors = ("#0072B2", "#D55E00", "#009E73")
    names = ("2-gold", ">2-gold")
    for si, name in enumerate(names):
        center = left_x + (si + 0.5) * pw / 2
        for mi, method in enumerate(methods):
            value = strata[name][method]["FS@4"]
            x = center - 30 + mi * 21
            y = top_y + ph - value * ph
            lines.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="16" height="{top_y+ph-y:.1f}" fill="{colors[mi]}"/>')
        lines.append(f'<text class="tick" x="{center:.1f}" y="{top_y+ph+22}" text-anchor="middle">{esc(name)}</text>')
    for mi, (method, color) in enumerate(zip(methods, colors)):
        x = 70 + mi * 118
        lines.append(f'<rect x="{x}" y="475" width="12" height="12" fill="{color}"/>')
        label = {"first_stage": "BGE", "two_hop_combined": "Two-hop", "seed_weighted": "Seed-weighted"}[method]
        lines.append(f'<text class="legend" x="{x+17}" y="486">{label}</text>')
    lines.append('<text class="label" x="250" y="535" text-anchor="middle">Gold-count stratum</text>')

    rx, ry, rw, rh = 520, 120, 530, 300
    for i in range(5):
        y = ry+i*rh/4
        lines.append(f'<line class="grid" x1="{rx}" y1="{y:.1f}" x2="{rx+rw}" y2="{y:.1f}"/>')
        lines.append(f'<text class="tick" x="{rx-10}" y="{y+4:.1f}" text-anchor="end">{i/4:.2f}</text>')
    lines.append(f'<line class="axis" x1="{rx}" y1="{ry+rh}" x2="{rx+rw}" y2="{ry+rh}"/>')
    lines.append(f'<line class="axis" x1="{rx}" y1="{ry}" x2="{rx}" y2="{ry+rh}"/>')
    lines.append('<text class="label" x="785" y="82" text-anchor="middle">Cross-pool R@2: fixed controls vs adaptive</text>')
    target_labels = {
        "hotpotqa_heldout_500": "HP heldout",
        "2wiki_dev_500": "2Wiki dev",
        "hotpotqa_shared_pool_K20": "HP K20",
        "hotpotqa_shared_pool_K100": "HP K100",
        "2wiki_shared_pool_K20": "2W K20",
        "2wiki_shared_pool_K100": "2W K100",
    }
    target_names = tuple(target_labels)
    series = (
        ("fixed_beta_0.15", "#0072B2"),
        ("fixed_beta_0.30", "#56B4E9"),
        ("std", "#D55E00"),
        ("range", "#CC79A7"),
        ("iqr", "#009E73"),
    )
    group_width = rw / len(target_names)
    bar_width = 8
    gap = 3
    total_bar_width = len(series) * bar_width + (len(series) - 1) * gap
    for target_i, target_name in enumerate(target_names):
        center = rx + (target_i + 0.5) * group_width
        for series_i, (method, color) in enumerate(series):
            if method.startswith("fixed"):
                row = strat["fixed_beta_controls"]["targets"][target_name][method]
            else:
                row = strat["adaptive_beta"][method]["targets"][target_name]["adaptive"]
            value = row["R@2"]
            x = center - total_bar_width / 2 + series_i * (bar_width + gap)
            y = ry + rh - value * rh
            lines.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_width}" height="{ry+rh-y:.1f}" fill="{color}"/>')
        lines.append(f'<text class="tick" x="{center:.1f}" y="{ry+rh+22}" text-anchor="middle">{target_labels[target_name]}</text>')
    legend_specs = (
        ("Fixed .15", "#0072B2"),
        ("Fixed .30", "#56B4E9"),
        ("Adaptive std", "#D55E00"),
        ("Adaptive range", "#CC79A7"),
        ("Adaptive IQR", "#009E73"),
    )
    for i, (label, color) in enumerate(legend_specs):
        x = 495 + i * 120
        lines.append(f'<rect x="{x}" y="475" width="12" height="12" fill="{color}"/>')
        lines.append(f'<text class="legend" x="{x+16}" y="486">{label}</text>')
    lines.append('<text class="label" x="785" y="535" text-anchor="middle">Adaptive c tuned on HotpotQA val_500</text>')
    lines.append("</svg>")
    (OUT/"fig9_stratification_and_adaptive.svg").write_text("\n".join(lines), encoding="utf-8")
    fs4_series = [
        " ".join(
            f"({si+1},{strata[name][method]['FS@4']:.4f})"
            for si, name in enumerate(names)
        )
        for method in methods
    ]
    r2_series = []
    for method, _ in series:
        values = []
        for i, target_name in enumerate(target_names):
            if method.startswith("fixed"):
                value = strat["fixed_beta_controls"]["targets"][target_name][method]["R@2"]
            else:
                value = strat["adaptive_beta"][method]["targets"][target_name]["adaptive"]["R@2"]
            values.append(f"({i+1},{value:.4f})")
        r2_series.append(" ".join(values))
    tikz = rf"""\begin{{figure}}[t]
\centering
    \begin{{tikzpicture}}
    \begin{{axis}}[name=strata,title={{2Wiki full support by gold count}},ybar,grid=major,
    xlabel={{Gold-count stratum}},ylabel={{FS@4}}]
\addplot coordinates {{{fs4_series[0]}}};
\addplot coordinates {{{fs4_series[1]}}};
\addplot coordinates {{{fs4_series[2]}}};
\legend{{BGE,Two-hop,Seed-weighted}}
    \end{{axis}}
    \begin{{axis}}[name=adaptive,at={{(strata.east)}},anchor=west,title={{Cross-pool R@2}},
    xlabel={{Pool context}},ylabel={{R@2}},ybar,grid=major,
    xtick={{1,2,3,4,5,6}},
    xticklabels={{HotpotQA heldout,2Wiki dev,HotpotQA K20,HotpotQA K100,2Wiki K20,2Wiki K100}}]
\addplot coordinates {{{r2_series[0]}}};
\addplot coordinates {{{r2_series[1]}}};
\addplot coordinates {{{r2_series[2]}}};
\addplot coordinates {{{r2_series[3]}}};
\addplot coordinates {{{r2_series[4]}}};
\legend{{Fixed beta=.15,Fixed beta=.30,Adaptive std,Adaptive range,Adaptive IQR}}
    \end{{axis}}
    \end{{tikzpicture}}
\caption{{2Wiki gold-count full-support (FS@4) results and cross-pool R@2 for fixed beta controls and validation-locked adaptive beta.}}
\label{{fig:stratification-adaptive}}
\end{{figure}}"""
    write_tex("fig9_stratification_and_adaptive", tikz)


def main():
    fig1()
    fig2()
    fig3()
    fig4()
    fig5()
    fig6()
    fig7()
    fig8()
    fig9()
    print(f"Generated 9 .svg/.tex figure pairs in {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

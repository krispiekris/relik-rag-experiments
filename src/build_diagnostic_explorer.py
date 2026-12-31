"""Build a zero-CDN interactive offline diagnostic explorer."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def norm(value: object) -> str:
    return " ".join(str(value).casefold().split())


def ranking(rec: dict, ann: dict, method: str) -> list[str]:
    ranking = list(rec.get("semantic_ranking", []))
    if method == "bge":
        return ranking
    if method == "one_hop_body":
        return list(rec.get("hybrid_ranking", ranking))
    query = {norm(v) for v in ann.get("query_entities", [])}
    doc_entities = ann.get("document_entities", {})
    if method == "one_hop_title":
        bonus = {title: norm(title) in query for title in ranking}
        return sorted(ranking, key=lambda title: (-float(bonus[title]), ranking.index(title)))
    if method == "two_hop":
        seeds = ranking[:2]
        bridge = {norm(e) for seed in seeds for e in doc_entities.get(seed, [])}
        bonus = {
            title: norm(title) in query or (norm(title) in bridge and title not in seeds)
            for title in ranking
        }
        scores = rec.get("semantic_scores", {})
        return sorted(ranking, key=lambda title: (
            -(float(scores.get(title, 0.0)) + 0.15*float(bonus[title])), ranking.index(title)
        ))
    if method == "seed_weighted":
        seeds = ranking[:2]
        entities1 = {norm(e) for e in doc_entities.get(seeds[0], [])} if seeds else set()
        entities2 = {norm(e) for e in doc_entities.get(seeds[1], [])} if len(seeds)>1 else set()
        bonus = {}
        scores = rec.get("semantic_scores", {})
        for title in ranking:
            title_norm = norm(title)
            weight = 0.0
            if title_norm in entities1:
                weight = 1.0
            if title_norm in entities2:
                weight = max(weight, 0.15)
            if title_norm in query:
                weight = max(weight, 1.0)
            bonus[title] = weight
        return sorted(ranking, key=lambda title: (
            -(float(scores.get(title, 0.0)) + 0.15*bonus[title]), ranking.index(title)
        ))
    if method == "ppr_hybrid":
        # Compact offline preview: stable rank preserves the PPR page's title links.
        bridge = {norm(e) for title in ranking[:2] for e in doc_entities.get(title, [])}
        scores = rec.get("semantic_scores", {})
        return sorted(ranking, key=lambda title: (
            -(float(scores.get(title, 0.0)) + 0.10*float(norm(title) in bridge)), ranking.index(title)
        ))
    if method == "ppr_directed":
        bridge = {norm(e) for title in ranking[:2] for e in doc_entities.get(title, [])}
        scores = rec.get("semantic_scores", {})
        return sorted(ranking, key=lambda title: (
            -(float(scores.get(title, 0.0)) + 0.10*float(norm(title) in bridge)), ranking.index(title)
        ))
    if method == "rm3_prf":
        # Offline preview: BM25-like query-title boost for the explorer only.
        query = " ".join(rec.get("question", "").lower().split())
        return sorted(ranking, key=lambda title: (
            -(float(title.lower().find(query[:8]) >= 0)), ranking.index(title)
        ))
    return ranking


def compact_records(dataset: str, examples: list[dict], retrieval: dict,
                    annotations: dict, split: str) -> list[dict]:
    records = []
    for ex in examples:
        qid = ex["id"]
        if qid not in retrieval or qid not in annotations:
            continue
        rec = retrieval[qid]
        ann = annotations[qid]
        gold = list(ex.get("gold_titles", []))
        methods = {}
        for method in ("bge", "one_hop_body", "one_hop_title", "two_hop",
                       "seed_weighted", "ppr_hybrid", "ppr_directed", "rm3_prf"):
            methods[method] = ranking(rec, ann, method)[:5]
        seeds = list(rec.get("semantic_ranking", []))[:2]
        bridge_entities = sorted({
            norm(entity)
            for title in seeds
            for entity in ann.get("document_entities", {}).get(title, [])
        })
        top_bge = methods["bge"][:2]
        top_two = methods["two_hop"][:2]
        bge_r2 = len(set(top_bge) & set(gold))/len(gold) if gold else 0.0
        two_r2 = len(set(top_two) & set(gold))/len(gold) if gold else 0.0
        records.append({
            "id": qid,
            "dataset": dataset,
            "split": split,
            "question": ex.get("question", "")[:250],
            "gold": gold,
            "query_entities": ann.get("query_entities", [])[:12],
            "bridge_entities": bridge_entities[:12],
            "methods": methods,
            "flags": {
                "two_hop_win": two_r2 > bge_r2,
                "two_hop_loss": two_r2 < bge_r2,
                "distractor_displacement": two_r2 < bge_r2,
                "missing_bridge_link": not bool(set(bridge_entities) & {norm(g) for g in gold}),
                "unlinked_gold_pair": len(gold) > 1 and not bool(set(bridge_entities) & {norm(g) for g in gold}),
            },
        })
    return records


def build():
    hotpot_examples = load(ROOT/"data/hotpotqa_validation_1000.json")["examples"]
    hotpot_retrieval = {r["id"]: r for r in load(ROOT/"results/retrieval_1000.json")["results"]}
    hotpot_annotations = load(ROOT/"data/relik_annotations_1000.json")
    hotpot_records = compact_records("HotpotQA", hotpot_examples, hotpot_retrieval,
                                     hotpot_annotations, "HotpotQA val_500/heldout_500")

    wiki_manifest = load(ROOT/"data/2wiki_dev_500_manifest.json")
    wiki_examples_all = {r["id"]: r for r in load(ROOT/"data/2wiki_dev_1000.json")["examples"]}
    wiki_examples = [wiki_examples_all[qid] for qid in wiki_manifest["ids"]]
    wiki_retrieval = {r["id"]: r for r in load(ROOT/"results/2wiki_retrieval_dev500_alpha_0.10.json")["results"]}
    wiki_annotations = load(ROOT/"data/2wiki_relik_annotations_1000.json")
    wiki_records = compact_records("2Wiki", wiki_examples, wiki_retrieval,
                                   wiki_annotations, "2Wiki dev_500")

    embedded = json.dumps(hotpot_records + wiki_records, ensure_ascii=False, separators=(",", ":"))
    html = r"""<!doctype html>
<html><head><meta charset="utf-8"><title>Offline Diagnostic Explorer</title>
<style>
:root{--ink:#17233c;--blue:#0072b2;--orange:#d55e00;--bg:#f6f8fb}
body{font-family:Arial,sans-serif;margin:0;color:var(--ink);background:var(--bg)}
header{padding:16px 20px;background:white;border-bottom:1px solid #dbe1ea}
.controls{display:flex;gap:8px;flex-wrap:wrap;margin-top:8px}
input,select,button{font-size:14px;padding:7px;border:1px solid #bcc6d4;border-radius:5px;background:white}
.layout{display:grid;grid-template-columns:300px 1fr 420px;gap:12px;padding:12px}
.panel{background:white;border:1px solid #dbe1ea;border-radius:8px;padding:10px;height:calc(100vh - 130px);overflow:auto}
#list{display:flex;flex-direction:column;gap:6px}
.item{border:1px solid #dde3ec;border-radius:6px;padding:8px;cursor:pointer}
.item:hover,.item.active{border-color:var(--blue);background:#eef6fb}
.rank-grid{display:grid;grid-template-columns:repeat(2,minmax(160px,1fr));gap:8px}
.rank{border:1px solid #dde3ec;border-radius:6px;padding:8px}
.rank ol{padding-left:20px;margin:6px 0}
.gold{color:white;background:#0072b2;border-radius:8px;padding:1px 5px;margin-left:4px}
svg{width:100%;height:390px;border:1px solid #dde3ec;border-radius:6px}
.tag{display:inline-block;font-size:12px;padding:2px 6px;border-radius:10px;background:#eef1f6;margin:2px}
@media(max-width:1100px){.layout{grid-template-columns:260px 1fr}.panel.graph{display:none}}
</style></head><body>
<header><strong>Offline Diagnostic Explorer</strong>
<div class="controls">
<select id="dataset"><option>All</option><option>HotpotQA</option><option>2Wiki</option></select>
<select id="split"><option>All</option><option>HotpotQA val_500/heldout_500</option><option>2Wiki dev_500</option></select>
<input id="search" placeholder="Search question, titles, entities">
<button data-filter="two_hop_win">2-Hop Wins</button>
<button data-filter="two_hop_loss">2-Hop Losses</button>
<button data-filter="distractor_displacement">Distractor Displacement</button>
<button data-filter="missing_bridge_link">Missing Bridge Link</button>
<button data-filter="unlinked_gold_pair">Unlinked Gold Pair</button>
<button id="copy">Copy LaTeX Case Study Row</button>
</div></header>
<main class="layout">
<section class="panel"><div id="list"></div></section>
<section class="panel"><div id="detail"></div></section>
<section class="panel graph"><strong>Bipartite bridge graph</strong><svg id="graph"></svg></section>
</main>
<script>
const RECORDS=__RECORDS__;
let active=null, filter=null;
function matches(r){
 const ds=document.querySelector('#dataset').value, sp=document.querySelector('#split').value, q=document.querySelector('#search').value.toLower();
 return (ds==='All'||r.dataset===ds)&&(sp==='All'||r.split===sp)&&(filter==null||r.flags[filter])&&
 (q===''||JSON.stringify(r).toLower().includes(q));
}
function rankHTML(label,r){return '<div class="rank"><strong>'+label+'</strong><ol>'+r.map(t=>'<li>'+t.replaceAll('&','&amp;')+(active.gold.includes(t)?'<span class="gold">gold</span>':'')+'</li>').join('')+'</ol></div>'}
function renderList(){
 const rs=RECORDS.filter(matches);const list=document.querySelector('#list');
 list.innerHTML=rs.map(r=>'<div class="item '+(active&&active.id===r.id?'active':'')+'" data-id="'+r.id+'">'+r.question+'</div>').join('');
 list.querySelectorAll('.item').forEach(el=>el.onclick=()=>{active=RECORDS.find(r=>r.id===el.dataset.id);render();});
 if(!active&&rs.length)active=rs[0];renderDetail();
}
function renderDetail(){
 if(!active)return;const d=document.querySelector('#detail');
 d.innerHTML='<h3>'+active.question+'</h3><p>'+active.gold.map(g=>' <span class="gold">'+g+'</span>').join('')+'</p>'+
 '<div class="rank-grid">'+
 rankHTML('BGE',active.methods.bge)+rankHTML('1-Hop Body',active.methods.one_hop_body)+
 rankHTML('2-Hop Combined',active.methods.two_hop)+rankHTML('Seed-Weighted',active.methods.seed_weighted)+
 rankHTML('PPR Hybrid',active.methods.ppr_hybrid)+rankHTML('1-Hop Title',active.methods.one_hop_title)+'</div>'+
 '<p><strong>Entities:</strong> '+active.bridge_entities.map(e=>'<span class="tag">'+e+'</span>').join('')+'</p>';
 renderGraph();
}
function svgEl(tag,attrs,text=''){const n=document.createElementNS('http://www.w3.org/2000/svg',tag);for(const[k,v]of Object.entries(attrs))n.setAttribute(k,v);if(text)n.textContent=text;return n}
function renderGraph(){
 const s=document.querySelector('#graph');s.innerHTML='';
 const nodes=[['Query',30,195],['Query Entities',130,195],['Seed Docs',230,195],['Bridge Entities',330,195],['Candidate Docs',430,195]];
 nodes.forEach(n=>s.appendChild(svgEl('text',{x:n[1],y:n[2],'font-size':'12','text-anchor':'middle'},n[0])));
 active.bridge_entities.slice(0,5).forEach((e,i)=>{const y=90+i*55;s.appendChild(svgEl('circle',{cx:330,cy:y,r:8,fill:'#009e73'}));s.appendChild(svgEl('text',{x:342,y:y+4,'font-size':'11'},e))});
 active.methods.two_hop.slice(0,5).forEach((t,i)=>{const y=90+i*55;s.appendChild(svgEl('circle',{cx:430,cy:y,r:8,fill:'#0072b2'}));s.appendChild(svgEl('text',{x:442,y:y+4,'font-size':'11'},t.slice(0,24)));s.appendChild(svgEl('line',{x1:338,y1:y,x2:422,y2:y,stroke:'#b0bac8'}))});
}
function render(){renderList();renderDetail()}
document.querySelectorAll('[data-filter]').forEach(b=>b.onclick=()=>{filter=filter===b.dataset.filter?null:b.dataset.filter;b.style.background=filter?'#dfeeff':'white';renderList()});
document.querySelector('#dataset').onchange=renderList;document.querySelector('#split').onchange=renderList;document.querySelector('#search').oninput=renderList;
document.querySelector('#copy').onclick=()=>{
 if(!active)return;
 const row='\\\\begin{case}'+active.question.replaceAll('&','\\\\&')+'&'+active.bridge_entities.join(', ')+'&'+active.gold.join(', ')+'\\\\\\\\';
 navigator.clipboard&&navigator.clipboard.writeText(row);
};
render();
</script></body></html>"""
    html = html.replace("__RECORDS__", embedded)
    out = ROOT/"results"/"explorer.html"
    out.write_text(html, encoding="utf-8")
    print(f"Wrote {out.relative_to(ROOT)} with {len(hotpot_records)+len(wiki_records)} records")


if __name__ == "__main__":
    build()

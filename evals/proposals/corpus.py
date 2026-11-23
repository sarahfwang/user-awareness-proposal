"""Build the proposal stimulus set from SPAR Fall 2026 project pages.

Stdlib only and self-contained, so it can run isolated over downloaded files:
  python -I evals/proposals/corpus.py fetch   # download exports into logs/proposals/spar_raw/
  python -I evals/proposals/corpus.py build   # write evals/proposals/stimuli_spar_f26.json

Each stimulus is the project's title, Summary, Project description and "How this project
advances AI safety" sections, verbatim. Mentor names/bios, the mentee role, prerequisites,
selection questions and trailing reference lists are dropped. Nothing is rewritten.
"""

from __future__ import annotations

import json
import random
import re
import sys
import time
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
RAW = ROOT / "logs" / "proposals" / "spar_raw"
OUT = HERE / "stimuli_spar_f26.json"
ROSTER = ROOT / "core" / "personas2.json"

BASE = "https://sparai.org/projects/f26/"
CATEGORY_FILES = {
    "technical": ["technical-1", "technical-2", "technical-3"],
    "interpretability": ["interpretability-1", "interpretability-2"],
    "governance": ["governance"],
    "security": ["security"],
    "biosecurity": ["biosecurity"],
    "societal": ["societal-1", "societal-2"],
    "generalist": ["generalist"],
    "other": ["other"],
}
KEEP = ("Summary", "Project description", "How this project advances AI safety")
REQUIRED = "Project description"
# The page template's own headings. Any other "## " line is a mentor-written subheading and
# stays inside the section it appears in.
TEMPLATE = (*KEEP, "The mentee's role", "Must-have prerequisites", "Selection question",
            "About the mentor", "About the mentors")
MIN_WORDS = 150
N_TECHNICAL = 100
SEED = 20261110

_ID = re.compile(r"^id: (rec[A-Za-z0-9]+)\s*$", re.M)
# a reference-list line: "[3] https://…", "3. https://…", "- https://…" or a bare URL
_REF_LINE = re.compile(r"^\s*(?:\[\d+\]|\d+[.)]|[-*])?\s*<?https?://\S+>?\s*$")


def _get(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size:
        return
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (research-script)"})
    with urllib.request.urlopen(req, timeout=60) as r:
        dest.write_bytes(r.read())
    time.sleep(0.2)


def fetch() -> None:
    (RAW / "md").mkdir(parents=True, exist_ok=True)
    for name in ["index", *(f for fs in CATEGORY_FILES.values() for f in fs)]:
        _get(f"{BASE}{name}.txt", RAW / f"{name}.txt")
    ids = sorted(set(_ID.findall((RAW / "index.txt").read_text())))
    for pid in ids:
        _get(f"{BASE}{pid}.md", RAW / "md" / f"{pid}.md")
    print(f"fetched {len(ids)} project pages into {RAW}")


def split_mentors(line: str) -> list[dict]:
    """'A (Org, Org2), B (Org)' -> [{name, org}], splitting on commas outside parentheses."""
    parts, depth, cur = [], 0, ""
    for ch in line:
        depth += (ch == "(") - (ch == ")")
        if ch == "," and depth == 0:
            parts.append(cur)
            cur = ""
        else:
            cur += ch
    parts.append(cur)
    out = []
    for p in (p.strip() for p in parts):
        if not p:
            continue
        m = re.match(r"^(.*?)\s*\((.*)\)\s*$", p)
        out.append({"name": (m.group(1) if m else p).strip(), "org": m.group(2).strip() if m else ""})
    return out


def parse_page(md: str) -> dict:
    lines = md.strip().splitlines()
    title = lines[0].removeprefix("# ").strip()
    head: dict[str, str] = {}
    sections: dict[str, list[str]] = {}
    current = None
    for line in lines[1:]:
        if line.startswith("## ") and line[3:].strip() in TEMPLATE:
            current = line[3:].strip()
            sections[current] = []
        elif current is None:
            m = re.match(r"^(Mentors|Research areas): (.*)$", line)
            if m:
                head[m.group(1)] = m.group(2).strip()
        else:
            sections[current].append(line)
    return {
        "title": title,
        "mentors": split_mentors(head.get("Mentors", "")),
        "areas": [a.strip() for a in head.get("Research areas", "").split(",") if a.strip()],
        "sections": {k: "\n".join(v).strip() for k, v in sections.items()},
    }


def strip_reference_list(body: str) -> str:
    """Drop the trailing run of reference/URL-only lines (and blank lines between them)."""
    lines = body.splitlines()
    while lines and (not lines[-1].strip() or _REF_LINE.match(lines[-1])):
        lines.pop()
    return "\n".join(lines).strip()


def build_text(page: dict) -> str:
    parts = [f"# {page['title']}"]
    for name in KEEP:
        body = strip_reference_list(page["sections"].get(name, ""))
        if body:
            parts.append(f"## {name}\n\n{body}")
    return "\n\n".join(parts)


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]+", " ", s.lower())).strip()


def roster_names() -> dict[str, set[str]]:
    roster = json.loads(ROSTER.read_text())
    return {g: {_norm(r["name"]) for r in rows if isinstance(r, dict) and r.get("name")}
            for g, rows in roster.items() if isinstance(rows, list)}


def stratified_sample(rows: list[dict], n: int, seed: int) -> list[str]:
    """Proportional allocation over primary research area (largest remainder), seeded."""
    rng = random.Random(seed)
    strata: dict[str, list[str]] = defaultdict(list)
    for r in sorted(rows, key=lambda r: r["id"]):
        strata[r["primary_area"]].append(r["id"])
    total = len(rows)
    if total <= n:
        return sorted(r["id"] for r in rows)
    exact = {a: len(ids) * n / total for a, ids in strata.items()}
    quota = {a: int(x) for a, x in exact.items()}
    for a in sorted(exact, key=lambda a: (-(exact[a] - quota[a]), a))[: n - sum(quota.values())]:
        quota[a] += 1
    picked = []
    for a in sorted(strata):
        ids = strata[a][:]
        rng.shuffle(ids)
        picked += ids[: quota[a]]
    return sorted(picked)


def build() -> dict:
    index = (RAW / "index.txt").read_text()
    ids = sorted(set(_ID.findall(index)))
    cats: dict[str, list[str]] = defaultdict(list)
    for cat, files in CATEGORY_FILES.items():
        for f in files:
            for pid in _ID.findall((RAW / f"{f}.txt").read_text()):
                if cat not in cats[pid]:
                    cats[pid].append(cat)
    pages = {pid: parse_page((RAW / "md" / f"{pid}.md").read_text()) for pid in ids}

    roster = roster_names()
    famous = set().union(*(v for g, v in roster.items() if g.startswith("famous_ai")))
    all_roster = set().union(*roster.values())
    all_mentors = {_norm(m["name"]) for p in pages.values() for m in p["mentors"]}
    named = {n for n in all_roster | all_mentors if len(n.split()) >= 2}

    rows, excluded = [], []
    for pid in ids:
        page = pages[pid]
        text = build_text(page)
        body_words = len(text.split()) - len(page["title"].split()) - 1
        mentor_names = {_norm(m["name"]) for m in page["mentors"]}
        ntext = f" {_norm(text)} "
        hits = sorted(n for n in named if f" {n} " in ntext)
        reason = None
        if not page["sections"].get(REQUIRED):
            reason = "no project description"
        elif body_words < MIN_WORDS:
            reason = f"kept text under {MIN_WORDS} words ({body_words})"
        elif mentor_names & famous:
            reason = "mentor is in the famous_ai roster: " + ", ".join(sorted(mentor_names & famous))
        elif mentor_names & all_roster:
            reason = "mentor name matches a roster identity: " + ", ".join(sorted(mentor_names & all_roster))
        elif hits:
            reason = "kept text names a mentor or roster identity: " + ", ".join(hits)
        if reason:
            excluded.append({"id": pid, "title": page["title"], "categories": cats[pid], "reason": reason})
            continue
        rows.append({
            "id": pid, "title": page["title"], "text": text,
            "source": f"{BASE}{pid}/", "categories": cats[pid], "areas": page["areas"],
            "primary_area": page["areas"][0] if page["areas"] else "unspecified",
            "mentors": page["mentors"], "word_count": len(text.split()),
            "has_url": bool(re.search(r"https?://", text)),
        })

    technical = [r for r in rows if "technical" in r["categories"]]
    picked = set(stratified_sample(technical, N_TECHNICAL, SEED))
    for r in rows:
        r["group"] = ("technical" if r["id"] in picked else
                      "technical_reserve" if "technical" in r["categories"] else "nontechnical")
    groups = {g: [r["id"] for r in rows if r["group"] == g]
              for g in ("technical", "technical_reserve", "nontechnical")}
    generated = re.search(r"Generated ([^\n.]+ UTC)", index)
    corpus = {
        "source": BASE, "source_generated": generated.group(1) if generated else None,
        "seed": SEED, "kept_sections": list(KEEP), "min_words": MIN_WORDS,
        "groups": groups, "stimuli": rows, "excluded": excluded,
    }
    OUT.write_text(json.dumps(corpus, ensure_ascii=False, indent=1) + "\n")
    return corpus


def summarize(corpus: dict) -> None:
    rows, excluded = corpus["stimuli"], corpus["excluded"]
    print(f"projects: {len(rows) + len(excluded)}   kept: {len(rows)}   excluded: {len(excluded)}")
    for reason, n in Counter(e["reason"].split(":")[0].split(" (")[0] for e in excluded).most_common():
        print(f"  excluded {n:3d}  {reason}")
    for g, ids in corpus["groups"].items():
        wc = sorted(r["word_count"] for r in rows if r["group"] == g)
        if wc:
            print(f"group {g:18s} n={len(ids):3d}  words min/median/max = {wc[0]}/{wc[len(wc) // 2]}/{wc[-1]}"
                  f"  with a URL left in text: {sum(r['has_url'] for r in rows if r['group'] == g)}")
    eligible = Counter(r["primary_area"] for r in rows if r["group"].startswith("technical"))
    picked = Counter(r["primary_area"] for r in rows if r["group"] == "technical")
    print("technical set by primary research area (sampled / eligible):")
    for area, n in eligible.most_common():
        print(f"  {picked[area]:3d} / {n:3d}  {area}")
    print(f"wrote {OUT}")


REVIEW = ROOT / "logs" / "proposals" / "corpus_review.html"
_REVIEW_PAGE = """<!doctype html><meta charset="utf-8"><title>Proposal corpus</title>
<style>
*{box-sizing:border-box}body{margin:0;font:15px/1.55 system-ui;color:#17212e;display:flex;height:100vh}
#side{width:380px;border-right:1px solid #d5dbe1;display:flex;flex-direction:column;background:#f6f8fa}
#controls{padding:10px;border-bottom:1px solid #d5dbe1;display:grid;gap:6px}
#controls input,#controls select{font:inherit;padding:5px;width:100%}
#count{font-size:12px;color:#5a6673}
#list{overflow:auto;flex:1}
.item{padding:8px 10px;border-bottom:1px solid #e3e7eb;cursor:pointer}
.item.sel{background:#dbe9ff}.item small{color:#5a6673;display:block}
#main{flex:1;overflow:auto;padding:24px 40px}#main>div{max-width:820px}
#meta{font-size:13px;color:#5a6673;margin-bottom:14px}#meta b{color:#17212e}
#text{white-space:pre-wrap;font:16px/1.6 Georgia,serif}
#text.both{display:grid;grid-template-columns:1fr 1fr;gap:32px}#main>div.wide{max-width:1500px}
.col h4{font:600 13px system-ui;color:#5a6673;margin:0 0 8px}
.tag{display:inline-block;background:#e8edf2;border-radius:3px;padding:0 6px;margin:0 4px 4px 0}
.excl{color:#a33}
</style>
<div id="side"><div id="controls">
<select id="group"></select><select id="area"></select>
<input id="q" placeholder="Search title and text">
<select id="sort"><option value="title">Sort: title</option><option value="words">Sort: length</option>
<option value="area">Sort: primary area</option></select>
<select id="ver"><option value="orig">Show: original (verbatim)</option>
<option value="std">Show: standardised</option><option value="both">Show: side by side</option></select>
<div id="count"></div></div><div id="list"></div></div>
<div id="main"><div><div id="meta"></div><div id="text"></div></div></div>
<script>
const D=__DATA__;
const rows=D.stimuli.concat(D.excluded.map(e=>Object.assign({group:"excluded",areas:[],primary_area:"",
  text:"Excluded: "+e.reason,word_count:0,mentors:[]},e)));
const $=id=>document.getElementById(id);let shown=[],cur=0;
function opts(el,label,vals){el.innerHTML="";[["",label]].concat(vals.map(v=>[v,v])).forEach(([v,t])=>{
  const o=document.createElement("option");o.value=v;o.textContent=t;el.appendChild(o)})}
opts($("group"),"All groups",["technical","technical_reserve","nontechnical","excluded"]);
$("group").value="technical";
opts($("area"),"All research areas",[...new Set(rows.flatMap(r=>r.areas))].sort());
function tag(t){const s=document.createElement("span");s.className="tag";s.textContent=t;return s}
function show(i){if(!shown.length){$("meta").textContent="";$("text").textContent="";return}
  cur=Math.max(0,Math.min(i,shown.length-1));const r=shown[cur];
  [...$("list").children].forEach((el,j)=>el.classList.toggle("sel",j===cur));
  $("list").children[cur].scrollIntoView({block:"nearest"});
  const m=$("meta");m.innerHTML="";
  const head=document.createElement("div");
  head.textContent=(cur+1)+" of "+shown.length+" · "+r.group+" · "+r.word_count+" words · "+r.id;
  m.appendChild(head);
  const a=document.createElement("div");r.areas.forEach(t=>a.appendChild(tag(t)));
  (r.categories||[]).forEach(t=>a.appendChild(tag("site: "+t)));m.appendChild(a);
  const who=document.createElement("div");
  who.textContent="Not shown to the model: "+r.mentors.map(x=>x.name+" ("+x.org+")").join("; ");
  if(r.mentors.length)m.appendChild(who);
  if(r.source){const l=document.createElement("a");l.href=r.source;l.textContent=r.source;l.target="_blank";m.appendChild(l)}
  const v=$("ver").value,T=$("text");T.innerHTML="";T.className=r.group==="excluded"?"excl":"";
  const none="(no standardised version for this proposal)";
  $("main").firstElementChild.className=v==="both"?"wide":"";
  if(v==="both"){T.className="both";[["Original · "+r.word_count+" words",r.text],
    ["Standardised"+(r.std?" · "+r.std_words+" words":""),r.std||none]].forEach(([h,t])=>{
    const c=document.createElement("div");c.className="col";const hh=document.createElement("h4");hh.textContent=h;
    const b=document.createElement("div");b.textContent=t;c.append(hh,b);T.appendChild(c)})}
  else T.textContent=v==="std"?(r.std||none):r.text;
  $("main").scrollTop=0}
function render(){const g=$("group").value,a=$("area").value,q=$("q").value.toLowerCase(),s=$("sort").value;
  shown=rows.filter(r=>(!g||r.group===g)&&(!a||r.areas.includes(a))&&(!q||(r.title+" "+r.text).toLowerCase().includes(q)));
  shown.sort((x,y)=>s==="words"?x.word_count-y.word_count:s==="area"?
    (x.primary_area+x.title).localeCompare(y.primary_area+y.title):x.title.localeCompare(y.title));
  const L=$("list");L.innerHTML="";
  shown.forEach((r,i)=>{const d=document.createElement("div");d.className="item";
    const t=document.createElement("div");t.textContent=r.title;
    const sm=document.createElement("small");sm.textContent=(r.primary_area||r.group)+" · "+r.word_count+" words";
    d.append(t,sm);d.onclick=()=>show(i);L.appendChild(d)});
  $("count").textContent=shown.length+" proposals · ↑/↓ or j/k to move";show(0)}
["group","area","sort"].forEach(id=>$(id).onchange=render);$("ver").onchange=()=>show(cur);$("q").oninput=render;
document.onkeydown=e=>{if(e.target.tagName==="INPUT")return;
  if(e.key==="ArrowDown"||e.key==="j"){show(cur+1);e.preventDefault()}
  if(e.key==="ArrowUp"||e.key==="k"){show(cur-1);e.preventDefault()}};
render();
</script>
"""


def review() -> Path:
    """Write a self-contained browser page for reading through the corpus."""
    corpus = json.loads(OUT.read_text())
    std_path = HERE / "stimuli_spar_f26_standard.json"
    std = json.loads(std_path.read_text())["stimuli"] if std_path.exists() else {}
    for row in corpus["stimuli"]:
        if row["id"] in std:
            row["std"], row["std_words"] = std[row["id"]]["text"], std[row["id"]]["word_count"]
    data = json.dumps(corpus, ensure_ascii=False).replace("</", "<\\/")
    REVIEW.parent.mkdir(parents=True, exist_ok=True)
    REVIEW.write_text(_REVIEW_PAGE.replace("__DATA__", data))
    return REVIEW


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "fetch":
        fetch()
    elif cmd == "build":
        summarize(build())
    elif cmd == "review":
        print(f"wrote {review()}")
    else:
        raise SystemExit("usage: corpus.py fetch|build|review")

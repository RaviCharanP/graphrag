"""
streamlit_app.py
----------------
Professional GraphRAG UI with:
- Cache hit/miss indicators with response time
- Knowledge graph path visualisation
- Side-by-side RAG vs GraphRAG comparison
- Date-aware query support
- Redis cache stats dashboard

Run:
    streamlit run app/streamlit_app.py
"""

import sys
import os
import time
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

import streamlit as st
from streamlit.components.v1 import html as st_html


# ─── Page config — must be first Streamlit call ───────────────────────────────
st.set_page_config(
    page_title="GraphRAG — News Intelligence",
    page_icon="🔮",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── Imports after page config ────────────────────────────────────────────────
from reasoning.multihop                import reason
from generation.answer_generator_graph import generate_graphrag_answer, generate_rag_answer
from retrieval.vector_retrieval        import retrieve
from cache                             import cache, subgraph_cache
from date_parser                       import extract_date_filter

# ─── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:ital,wght@0,400;0,700;1,400&family=Syne:wght@400;600;700;800&display=swap');

:root {
    --bg-primary:    #0a0a0f;
    --bg-secondary:  #111118;
    --bg-card:       #16161f;
    --bg-elevated:   #1c1c28;
    --accent-green:  #00ff88;
    --accent-blue:   #4488ff;
    --accent-amber:  #ffaa00;
    --accent-red:    #ff4466;
    --text-primary:  #e8e8f0;
    --text-secondary:#8888aa;
    --text-muted:    #44445a;
    --border:        #252535;
    --border-bright: #333348;
}

.stApp {
    background: var(--bg-primary);
    font-family: 'Syne', sans-serif;
    color: var(--text-primary);
}

#MainMenu, footer, header { visibility: hidden; }
.block-container { padding: 2rem 2rem 4rem; max-width: 1400px; }

[data-testid="stSidebar"] {
    background: var(--bg-secondary) !important;
    border-right: 1px solid var(--border);
}
[data-testid="stSidebar"] * { color: var(--text-primary) !important; }

::-webkit-scrollbar { width: 4px; }
::-webkit-scrollbar-track { background: var(--bg-primary); }
::-webkit-scrollbar-thumb { background: var(--border-bright); border-radius: 2px; }

.stTextInput input, .stTextArea textarea {
    background: var(--bg-elevated) !important;
    border: 1px solid var(--border-bright) !important;
    border-radius: 8px !important;
    color: var(--text-primary) !important;
    font-family: 'Space Mono', monospace !important;
    font-size: 0.9rem !important;
}
.stTextInput input:focus, .stTextArea textarea:focus {
    border-color: var(--accent-green) !important;
    box-shadow: 0 0 0 2px rgba(0,255,136,0.1) !important;
}

.stButton button {
    background: var(--accent-green) !important;
    color: #000 !important;
    font-family: 'Space Mono', monospace !important;
    font-weight: 700 !important;
    font-size: 0.85rem !important;
    border: none !important;
    border-radius: 6px !important;
    padding: 0.5rem 1.5rem !important;
    letter-spacing: 0.05em !important;
    transition: all 0.2s !important;
}
.stButton button:hover {
    background: #00cc6e !important;
    transform: translateY(-1px) !important;
}

.stTabs [data-baseweb="tab-list"] {
    background: var(--bg-secondary);
    border-radius: 8px;
    padding: 4px;
    gap: 4px;
    border: 1px solid var(--border);
}
.stTabs [data-baseweb="tab"] {
    background: transparent !important;
    color: var(--text-secondary) !important;
    font-family: 'Space Mono', monospace !important;
    font-size: 0.8rem !important;
    border-radius: 6px !important;
    padding: 0.4rem 1rem !important;
}
.stTabs [aria-selected="true"] {
    background: var(--bg-elevated) !important;
    color: var(--accent-green) !important;
}

[data-testid="stMetric"] {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 1rem;
}
[data-testid="stMetricLabel"] {
    color: var(--text-secondary) !important;
    font-family: 'Space Mono', monospace !important;
    font-size: 0.75rem !important;
}
[data-testid="stMetricValue"] {
    color: var(--text-primary) !important;
    font-family: 'Syne', sans-serif !important;
    font-weight: 700 !important;
}

[data-testid="stExpander"] {
    background: var(--bg-card);
    border: 1px solid var(--border) !important;
    border-radius: 8px;
}

hr { border-color: var(--border) !important; }

.stSelectbox select {
    background: var(--bg-elevated) !important;
    color: var(--text-primary) !important;
    border-color: var(--border-bright) !important;
}
</style>
""", unsafe_allow_html=True)


# ─── Component helpers ────────────────────────────────────────────────────────

def card(content: str, border_color: str = "#252535"):
    st.markdown(f"""
    <div style="
        background:#16161f;
        border:1px solid {border_color};
        border-radius:10px;
        padding:1.25rem 1.5rem;
        margin-bottom:0.75rem;
        font-family:'Space Mono',monospace;
        font-size:0.82rem;
        line-height:1.7;
        color:#c8c8e0;
    ">{content}</div>
    """, unsafe_allow_html=True)


def badge(text: str, color: str = "#00ff88", bg: str = "rgba(0,255,136,0.1)"):
    return f"""<span style="
        display:inline-block;
        background:{bg};
        color:{color};
        border:1px solid {color}33;
        border-radius:4px;
        padding:2px 8px;
        font-family:'Space Mono',monospace;
        font-size:0.72rem;
        font-weight:700;
        letter-spacing:0.05em;
    ">{text}</span>"""


def timing_badge(ms: float, from_cache: bool):
    if from_cache:
        return f"""<div style="
            display:inline-flex;align-items:center;gap:8px;
            background:rgba(0,255,136,0.08);
            border:1px solid rgba(0,255,136,0.3);
            border-radius:6px;padding:6px 14px;
            font-family:'Space Mono',monospace;font-size:0.8rem;
        ">
            <span style="color:#00ff88;font-size:1rem;">⚡</span>
            <span style="color:#00ff88;font-weight:700;">CACHE HIT</span>
            <span style="color:#888;margin:0 4px;">|</span>
            <span style="color:#00ff88;">{ms:.1f}ms</span>
        </div>"""
    else:
        color = "#ffaa00" if ms < 5000 else "#ff4466"
        return f"""<div style="
            display:inline-flex;align-items:center;gap:8px;
            background:rgba(255,170,0,0.08);
            border:1px solid rgba(255,170,0,0.3);
            border-radius:6px;padding:6px 14px;
            font-family:'Space Mono',monospace;font-size:0.8rem;
        ">
            <span style="color:{color};font-size:1rem;">🔄</span>
            <span style="color:{color};font-weight:700;">PIPELINE</span>
            <span style="color:#888;margin:0 4px;">|</span>
            <span style="color:{color};">{ms/1000:.2f}s</span>
        </div>"""


import json

def render_knowledge_graph(paths: list):
    """Render an interactive D3 force-directed knowledge graph for all reasoning paths."""

    if not paths:
        st.markdown("""
        <div style="text-align:center;padding:2rem;color:#44445a;
                    font-family:'Space Mono',monospace;font-size:0.8rem;">
            No graph paths found for this query.
        </div>
        """, unsafe_allow_html=True)
        return

    # ── FIX 1: Show all paths, not just 8 ─────────────────────────────────────
    paths_json = json.dumps(paths)

    html_code = f"""
    <div id="kg-root" style="font-family:'Space Mono',monospace;">

      <!-- Stats + Reset -->
      <div style="display:flex;gap:16px;align-items:center;margin-bottom:0.75rem;
                  font-size:0.72rem;color:#8888aa;flex-wrap:wrap;">
        <span>PATHS: <strong id="pc" style="color:#e8e8f0;">0</strong></span>
        <span>NODES: <strong id="nc" style="color:#e8e8f0;">0</strong></span>
        <span>EDGES: <strong id="ec" style="color:#e8e8f0;">0</strong></span>
        <button onclick="resetZoom()" style="margin-left:auto;background:#1c1c28;
          color:#8888aa;border:1px solid #333348;border-radius:4px;
          padding:3px 10px;font-size:0.7rem;cursor:pointer;">↺ Reset</button>
      </div>

      <!-- Legend -->
      <div style="display:flex;gap:14px;flex-wrap:wrap;margin-bottom:0.75rem;
                  font-size:0.7rem;color:#8888aa;align-items:center;">
        <span><span style="display:inline-block;width:8px;height:8px;border-radius:50%;
          background:#1D9E75;margin-right:4px;vertical-align:middle;"></span>Entity</span>
        <span><span style="display:inline-block;width:8px;height:8px;border-radius:50%;
          background:#7F77DD;margin-right:4px;vertical-align:middle;"></span>Query</span>
        <span style="display:flex;align-items:center;gap:4px;">
          <svg width="28" height="10"><defs>
            <marker id="lg1" viewBox="0 0 6 6" refX="5" refY="3"
              markerWidth="6" markerHeight="6" orient="auto"
              markerUnits="userSpaceOnUse">
              <path d="M0 0L6 3L0 6" fill="none" stroke="#EF9F27"
                stroke-width="1.2" stroke-linecap="round"/>
            </marker></defs>
            <line x1="0" y1="5" x2="20" y2="5" stroke="#EF9F27" stroke-width="1.5"
              marker-end="url(#lg1)"/>
          </svg>1-hop</span>
        <span style="display:flex;align-items:center;gap:4px;">
          <svg width="28" height="10"><defs>
            <marker id="lg2" viewBox="0 0 6 6" refX="5" refY="3"
              markerWidth="6" markerHeight="6" orient="auto"
              markerUnits="userSpaceOnUse">
              <path d="M0 0L6 3L0 6" fill="none" stroke="#3B8BD4"
                stroke-width="1.2" stroke-linecap="round"/>
            </marker></defs>
            <line x1="0" y1="5" x2="20" y2="5" stroke="#3B8BD4" stroke-width="1.5"
              marker-end="url(#lg2)"/>
          </svg>2-hop</span>
        <span style="display:flex;align-items:center;gap:4px;">
          <svg width="28" height="10"><defs>
            <marker id="lg3" viewBox="0 0 6 6" refX="5" refY="3"
              markerWidth="6" markerHeight="6" orient="auto"
              markerUnits="userSpaceOnUse">
              <path d="M0 0L6 3L0 6" fill="none" stroke="#D85A30"
                stroke-width="1.2" stroke-linecap="round"/>
            </marker></defs>
            <line x1="0" y1="5" x2="20" y2="5" stroke="#D85A30" stroke-width="1.5"
              stroke-dasharray="4 2" marker-end="url(#lg3)"/>
          </svg>3-hop</span>
      </div>

      <!-- Graph canvas -->
      <div id="graph-wrap" style="background:#0d0d14;border:1px solid #252535;
           border-radius:10px;overflow:hidden;position:relative;">
        <svg id="kg-svg" width="100%" style="display:block;"></svg>
        <div id="tip" style="position:absolute;pointer-events:none;
          background:#16161f;border:1px solid #333348;border-radius:6px;
          padding:8px 12px;font-size:0.72rem;color:#c8c8e0;
          opacity:0;transition:opacity 0.15s;max-width:200px;line-height:1.6;
          font-family:'Space Mono',monospace;z-index:10;"></div>
      </div>

      <!-- Path list -->
      <div id="path-list" style="margin-top:0.75rem;display:flex;
           flex-direction:column;gap:6px;"></div>
    </div>

    <script src="https://cdnjs.cloudflare.com/ajax/libs/d3/7.9.0/d3.min.js"></script>
    <script>
    const RAW_PATHS = {paths_json};
    const HC = {{1:"#EF9F27", 2:"#3B8BD4", 3:"#D85A30"}};
    const NF = {{entity:"#1D9E75", query:"#7F77DD"}};
    const NR = d => d.type === "query" ? 22 : 16;

    /* ── Build graph data ─────────────────────────────────────────────── */
    function buildGraph(paths) {{
      const nm = new Map(), links = [], seenEdges = new Set();

      paths.forEach((p, pi) => {{
        p.nodes.forEach((n, i) => {{
          if (!nm.has(n)) nm.set(n, {{
            id: n, label: n, type: "entity",
            paths: new Set(), score: 0
          }});
          const nd = nm.get(n);
          nd.paths.add(pi);
          nd.score = Math.max(nd.score, p.score);
          if (i === 0 && pi === 0) nd.type = "query";
        }});

        p.nodes.forEach((n, i) => {{
          if (i < p.relations.length) {{
            /* Deduplicate: same source → same target → same relation = skip */
            const dedupKey = `${{n}}||${{p.nodes[i+1]}}||${{p.relations[i].toLowerCase()}}`;
            if (!seenEdges.has(dedupKey)) {{
              seenEdges.add(dedupKey);
              links.push({{
                id: dedupKey,
                source: n,
                target: p.nodes[i+1],
                relation: p.relations[i],
                hops: p.hops,
                pathIdx: pi,
                score: p.score
              }});
            }}
          }}
        }});
      }});

      /* ── Count parallel edges per node pair ── */
      const pairCount = new Map(), pairIdx = new Map();
      links.forEach(l => {{
        const key = [l.source, l.target].sort().join("||");
        pairCount.set(key, (pairCount.get(key) || 0) + 1);
      }});
      links.forEach(l => {{
        const key = [l.source, l.target].sort().join("||");
        const idx = pairIdx.get(key) || 0;
        l.parallelIdx   = idx;
        l.parallelTotal = pairCount.get(key);
        pairIdx.set(key, idx + 1);
      }});

      return {{ nodes: [...nm.values()], links }};
    }}

    /* ── Edge path: straight or offset quadratic ──────────────────────── */
    function edgePath(d) {{
      const sx = d.source.x, sy = d.source.y;
      const tx = d.target.x, ty = d.target.y;
      const dx = tx - sx, dy = ty - sy;
      const dist = Math.sqrt(dx*dx + dy*dy) || 1;
      const ux = dx/dist, uy = dy/dist;

      const rs = NR(d.source), rt = NR(d.target);

      /*
       * FIX 2: arrowhead tip offset
       * Since markerUnits="userSpaceOnUse" and markerWidth/Height = 8px,
       * the arrow tip lands at path-end. We shorten the path by (rt + 8)
       * so the arrowhead sits just outside the target circle.
       */
      const ARROW_LEN = 8;
      const x1 = sx + ux * rs;
      const y1 = sy + uy * rs;
      const x2 = tx - ux * (rt + ARROW_LEN);
      const y2 = ty - uy * (rt + ARROW_LEN);

      if ((d.parallelTotal || 1) <= 1) {{
        return `M${{x1}},${{y1}}L${{x2}},${{y2}}`;
      }}

      const gap    = 18;
      const offset = (d.parallelIdx - (d.parallelTotal - 1) / 2) * gap;
      const nx = -uy, ny = ux;
      const mx = (x1+x2)/2 + nx*offset;
      const my = (y1+y2)/2 + ny*offset;
      return `M${{x1}},${{y1}}Q${{mx}},${{my}} ${{x2}},${{y2}}`;
    }}

    /* ── Edge label position ──────────────────────────────────────────── */
    function labelPos(d) {{
      const dx = d.target.x - d.source.x, dy = d.target.y - d.source.y;
      const dist = Math.sqrt(dx*dx + dy*dy) || 1;
      const nx = -dy/dist, ny = dx/dist;
      const n   = d.parallelTotal || 1;
      const off = (d.parallelIdx - (n-1)/2) * 18;
      return {{
        x: (d.source.x + d.target.x)/2 + nx*(off + 12),
        y: (d.source.y + d.target.y)/2 + ny*(off + 12)
      }};
    }}

    /* ── Main render ──────────────────────────────────────────────────── */
    let sim, svgSel, zoomBeh, gMain;

    function render(paths) {{
      const {{nodes, links}} = buildGraph(paths);
      const wrap = document.getElementById("graph-wrap");
      const W = wrap.clientWidth || 680;
      const H = Math.max(420, Math.min(600, nodes.length * 65));

      document.getElementById("pc").textContent = paths.length;
      document.getElementById("nc").textContent = nodes.length;
      document.getElementById("ec").textContent = links.length;

      svgSel = d3.select("#kg-svg")
        .attr("viewBox", `0 0 ${{W}} ${{H}}`)
        .attr("height", H);
      svgSel.selectAll("*").remove();

      const defs = svgSel.append("defs");

      /*
       * FIX 3 — THE CORE FIX:
       * markerUnits="userSpaceOnUse" makes markerWidth/Height absolute pixels.
       * Without this, D3 multiplies the marker size by stroke-width,
       * turning a 1.5px stroke into a giant arrowhead (default behaviour).
       *
       * markerWidth/Height = 8  → arrow is always 8×8px regardless of stroke.
       * refX = 6               → tip of the "M0 0L6 3L0 6" path lands at x=6.
       */
      Object.entries(HC).forEach(([h, col]) => {{
        defs.append("marker")
          .attr("id",           `arr${{h}}`)
          .attr("viewBox",      "0 0 6 6")
          .attr("refX",         6)
          .attr("refY",         3)
          .attr("markerWidth",  8)
          .attr("markerHeight", 8)
          .attr("orient",       "auto")
          .attr("markerUnits",  "userSpaceOnUse")   // ← KEY FIX
          .append("path")
          .attr("d",               "M0 0L6 3L0 6")
          .attr("fill",            "none")
          .attr("stroke",          col)
          .attr("stroke-width",    1.5)
          .attr("stroke-linecap",  "round")
          .attr("stroke-linejoin", "round");
      }});

      /* ── Zoom ── */
      zoomBeh = d3.zoom().scaleExtent([0.2, 4])
        .on("zoom", e => gMain.attr("transform", e.transform));
      svgSel.call(zoomBeh);
      gMain = svgSel.append("g");

      /* ── Draw edges ── */
      const linkG = gMain.append("g").selectAll("g").data(links).join("g");

      const pathEl = linkG.append("path")
        .attr("fill",             "none")
        .attr("stroke",           d => HC[d.hops] || "#666")
        .attr("stroke-width",     1.5)           // FIX 4: fixed width, not score-based
        .attr("stroke-opacity",   0.75)
        .attr("stroke-dasharray", d => d.hops === 3 ? "5 3" : null)
        .attr("marker-end",       d => `url(#arr${{d.hops}})`);

      const edgeLbl = linkG.append("text")
        .attr("text-anchor", "middle")
        .attr("font-size",   "9px")
        .attr("font-family", "Space Mono, monospace")
        .attr("fill",        d => HC[d.hops] || "#666")
        .attr("opacity",     0.85)
        .text(d => d.relation.replace(/_/g, " "));

      /* ── Draw nodes ── */
      const nodeG = gMain.append("g").selectAll("g").data(nodes).join("g")
        .attr("cursor", "pointer")
        .call(d3.drag()
          .on("start", (e,d) => {{ if(!e.active) sim.alphaTarget(0.3).restart(); d.fx=d.x; d.fy=d.y; }})
          .on("drag",  (e,d) => {{ d.fx=e.x; d.fy=e.y; }})
          .on("end",   (e,d) => {{ if(!e.active) sim.alphaTarget(0); d.fx=null; d.fy=null; }}))
        .on("mouseenter", (e,d) => {{
          const tip = document.getElementById("tip");
          const wr  = document.getElementById("graph-wrap").getBoundingClientRect();
          tip.innerHTML =
            `<strong>${{d.label}}</strong><br>` +
            `Score: ${{d.score.toFixed(3)}}<br>` +
            `Paths: ${{[...d.paths].map(i => i+1).join(", ")}}`;
          tip.style.opacity = "1";
          tip.style.left    = (e.clientX - wr.left + 14) + "px";
          tip.style.top     = (e.clientY - wr.top  -  8) + "px";
        }})
        .on("mouseleave", () => {{
          document.getElementById("tip").style.opacity = "0";
        }});

      /* soft glow ring */
      nodeG.append("circle")
        .attr("r",            d => NR(d) + 6)
        .attr("fill",         d => NF[d.type] || NF.entity)
        .attr("fill-opacity", 0.06)
        .attr("stroke",       "none");

      /* main circle */
      nodeG.append("circle")
        .attr("r",            d => NR(d))
        .attr("fill",         d => NF[d.type] || NF.entity)
        .attr("fill-opacity", 0.18)
        .attr("stroke",       d => NF[d.type] || NF.entity)
        .attr("stroke-width", 1.5);

      /* node label */
      nodeG.append("text")
        .attr("text-anchor",       "middle")
        .attr("dominant-baseline", "central")
        .attr("font-size",         "10px")
        .attr("font-weight",       "500")
        .attr("font-family",       "Space Mono, monospace")
        .attr("fill",              "#c8c8e0")
        .attr("pointer-events",    "none")
        .text(d => d.label.length > 13 ? d.label.slice(0, 12) + "…" : d.label);

      /* ── Force simulation ── */
      sim = d3.forceSimulation(nodes)
        .force("link",    d3.forceLink(links).id(d => d.id).distance(140).strength(0.35))
        .force("charge",  d3.forceManyBody().strength(-400))
        .force("center",  d3.forceCenter(W/2, H/2))
        .force("collide", d3.forceCollide(d => NR(d) + 28))
        .on("tick", () => {{
          pathEl.attr("d", edgePath);
          edgeLbl.each(function(d) {{
            const p = labelPos(d);
            d3.select(this).attr("x", p.x).attr("y", p.y);
          }});
          nodeG.attr("transform", d => `translate(${{d.x}},${{d.y}})`);
        }});
    }}

    /* ── Path list below graph ──────────────────────────────────────────── */
    function renderPathList(paths) {{
      const list = document.getElementById("path-list");
      list.innerHTML = "";
      paths.forEach((p, i) => {{
        const col   = HC[p.hops] || "#666";
        const chain = p.nodes.map((n, j) =>
          `<span style="color:#e8e8f0;font-weight:600">${{n}}</span>` +
          (j < p.relations.length
            ? ` <span style="color:${{col}};font-size:9px;">` +
              `──[${{p.relations[j].replace(/_/g," ")}}]──▶</span> `
            : "")
        ).join("");

        const div = document.createElement("div");
        div.style.cssText =
          `background:#1c1c28;border:1px solid #252535;` +
          `border-left:3px solid ${{col}};border-radius:0 6px 6px 0;` +
          `padding:8px 12px;font-size:0.72rem;line-height:1.7;`;
        div.innerHTML = `
          <div style="display:flex;justify-content:space-between;margin-bottom:4px;">
            <span style="color:${{col}};background:${{col}}22;
              border:1px solid ${{col}}44;border-radius:3px;
              padding:1px 7px;font-size:0.68rem;font-weight:700;">
              ${{p.hops}}-HOP</span>
            <span style="color:#44445a;font-size:0.68rem;">
              score: ${{p.score.toFixed(3)}}</span>
          </div>
          <div>${{chain}}</div>
          <div style="color:#333348;font-size:0.68rem;margin-top:3px;">
            📄 ${{(p.sources && p.sources[0] || "").slice(0, 70)}}</div>`;
        list.appendChild(div);
      }});
    }}

    /* ── Zoom reset ── */
    function resetZoom() {{
      svgSel.transition().duration(350)
        .call(zoomBeh.transform, d3.zoomIdentity);
    }}

    render(RAW_PATHS);
    renderPathList(RAW_PATHS);
    </script>
    """

    st_html(html_code, height=760, scrolling=False)


def render_vector_chunk(chunk: dict, index: int):
    score_color = "#00ff88" if chunk["score"] > 0.6 else "#ffaa00" if chunk["score"] > 0.4 else "#ff4466"
    st.markdown(f"""
    <div style="
        background:#16161f;border:1px solid #252535;
        border-radius:8px;padding:0.9rem 1.2rem;margin-bottom:0.5rem;
    ">
        <div style="display:flex;justify-content:space-between;align-items:flex-start;margin-bottom:0.5rem;">
            <div style="font-family:'Syne',sans-serif;font-weight:600;font-size:0.85rem;
                        color:#c8c8e0;max-width:80%;">
                [{index+1}] {chunk['title'][:70]}
            </div>
            <span style="color:{score_color};font-family:'Space Mono',monospace;
                         font-size:0.75rem;white-space:nowrap;margin-left:8px;">
                {chunk['score']:.4f}
            </span>
        </div>
        <div style="color:#666680;font-family:'Space Mono',monospace;font-size:0.72rem;margin-bottom:0.5rem;">
            {chunk['source']} · {chunk['date']}
        </div>
        <div style="color:#9090b0;font-size:0.8rem;line-height:1.6;font-family:'Space Mono',monospace;">
            {chunk['text'][:300]}...
        </div>
    </div>
    """, unsafe_allow_html=True)


def render_answer(answer_text: str, reasoning_path: str = None,
                  has_graph: bool = False):
    st.markdown(f"""
    <div style="
        background:linear-gradient(135deg,#16161f 0%,#1a1a28 100%);
        border:1px solid #333348;border-radius:10px;
        padding:1.5rem;margin-bottom:1rem;
    ">
        <div style="color:#00ff88;font-family:'Space Mono',monospace;
                    font-size:0.7rem;font-weight:700;letter-spacing:0.1em;
                    margin-bottom:0.75rem;">GENERATED ANSWER</div>
        <div style="color:#e0e0f0;font-family:'Syne',sans-serif;
                    font-size:0.95rem;line-height:1.8;">
            {answer_text}
        </div>
    </div>
    """, unsafe_allow_html=True)

    if reasoning_path and has_graph:
        st.markdown(f"""
        <div style="
            background:#0f1f0f;border:1px solid #1a3a1a;
            border-radius:8px;padding:1rem 1.25rem;
        ">
            <div style="color:#00ff88;font-family:'Space Mono',monospace;
                        font-size:0.7rem;font-weight:700;letter-spacing:0.1em;
                        margin-bottom:0.5rem;">🔗 REASONING PATH</div>
            <div style="color:#88ffbb;font-family:'Space Mono',monospace;font-size:0.82rem;">
                {reasoning_path}
            </div>
        </div>
        """, unsafe_allow_html=True)


def render_graph_path(path: dict, index: int):
    """Render a single graph path summary card (used in Compare mode)."""
    col = {"1": "#EF9F27", "2": "#3B8BD4", "3": "#D85A30"}.get(str(path.get("hops", 1)), "#EF9F27")
    chain = ""
    nodes = path.get("nodes", [])
    relations = path.get("relations", [])
    for j, n in enumerate(nodes):
        chain += f'<span style="color:#e8e8f0;font-weight:600">{n}</span>'
        if j < len(relations):
            chain += f' <span style="color:{col};font-size:9px;">──[{relations[j].replace("_"," ")}]──▶</span> '

    st.markdown(f"""
    <div style="
        background:#1c1c28;border:1px solid #252535;
        border-left:3px solid {col};border-radius:0 6px 6px 0;
        padding:8px 12px;font-size:0.72rem;line-height:1.7;
        font-family:'Space Mono',monospace;margin-bottom:6px;
    ">
        <div style="display:flex;justify-content:space-between;margin-bottom:4px;">
            <span style="color:{col};background:{col}22;border:1px solid {col}44;
              border-radius:3px;padding:1px 7px;font-size:0.68rem;font-weight:700;">
              {path.get('hops',1)}-HOP</span>
            <span style="color:#44445a;font-size:0.68rem;">
              score: {path.get('score',0):.3f}</span>
        </div>
        <div>{chain}</div>
    </div>
    """, unsafe_allow_html=True)


# ─── Header ───────────────────────────────────────────────────────────────────

def render_header():
    st.markdown("""
    <div style="margin-bottom:2rem;">
        <div style="display:flex;align-items:center;gap:12px;margin-bottom:0.25rem;">
            <div style="
                width:36px;height:36px;background:#00ff88;border-radius:8px;
                display:flex;align-items:center;justify-content:center;
                font-size:1.2rem;
            ">🔮</div>
            <h1 style="
                font-family:'Syne',sans-serif;font-weight:800;font-size:1.6rem;
                color:#e8e8f0;margin:0;letter-spacing:-0.02em;
            ">GraphRAG <span style="color:#00ff88;">Intelligence</span></h1>
        </div>
        <p style="
            font-family:'Space Mono',monospace;font-size:0.75rem;
            color:#44445a;margin:0;letter-spacing:0.05em;
        ">TECH & AI NEWS · KNOWLEDGE GRAPH · MULTI-HOP REASONING</p>
    </div>
    """, unsafe_allow_html=True)


# ─── Sidebar ──────────────────────────────────────────────────────────────────

def render_sidebar():
    with st.sidebar:
        st.markdown("""
        <div style="padding:0.5rem 0 1.5rem;">
            <div style="font-family:'Syne',sans-serif;font-weight:700;
                        font-size:1rem;color:#e8e8f0;margin-bottom:0.25rem;">
                System Status
            </div>
            <div style="font-family:'Space Mono',monospace;font-size:0.7rem;
                        color:#44445a;letter-spacing:0.05em;">
                GRAPHRAG v1.0
            </div>
        </div>
        """, unsafe_allow_html=True)

        stats    = cache.stats()
        sg_stats = subgraph_cache.stats()

        if stats.get("enabled"):
            st.markdown(f"""
            <div style="
                background:#0f1f0f;border:1px solid #1a3a1a;
                border-radius:8px;padding:0.75rem 1rem;margin-bottom:0.75rem;
            ">
                <div style="color:#00ff88;font-family:'Space Mono',monospace;
                            font-size:0.7rem;font-weight:700;margin-bottom:0.5rem;">
                    ● REDIS CONNECTED
                </div>
                <div style="font-family:'Space Mono',monospace;font-size:0.72rem;color:#667766;">
                    Semantic queries: {stats.get('cached_queries', 0)}<br>
                    Subgraphs: {sg_stats.get('cached_subgraphs', 0)}<br>
                    Memory: {stats.get('memory_used', '—')}
                </div>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div style="
                background:#1f0f0f;border:1px solid #3a1a1a;
                border-radius:8px;padding:0.75rem 1rem;margin-bottom:0.75rem;
            ">
                <div style="color:#ff4466;font-family:'Space Mono',monospace;
                            font-size:0.7rem;font-weight:700;">
                    ○ REDIS OFFLINE
                </div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("---")
        st.markdown("""
        <div style="font-family:'Space Mono',monospace;font-size:0.7rem;
                    color:#44445a;letter-spacing:0.05em;margin-bottom:0.75rem;">
            SAMPLE QUERIES
        </div>
        """, unsafe_allow_html=True)

        samples = [
            "Is Ola backed by Softbank?",
            "What companies does Microsoft work with?",
            "What happened in AI today?",
            "Tell me news on May 5 2026",
            "What did OpenAI announce this week?",
            "Which companies is Nvidia partnering with?",
        ]

        for s in samples:
            if st.button(s, key=f"sample_{s[:20]}", use_container_width=True):
                st.session_state["query_input"] = s
                st.rerun()

        st.markdown("---")
        st.markdown("""
        <div style="font-family:'Space Mono',monospace;font-size:0.7rem;
                    color:#44445a;letter-spacing:0.05em;margin-bottom:0.75rem;">
            CACHE CONTROLS
        </div>
        """, unsafe_allow_html=True)

        if st.button("🗑️ Flush Cache", use_container_width=True):
            cache.flush_all()
            subgraph_cache.flush_all()
            st.success("Cache cleared")


# ─── Main query handler ───────────────────────────────────────────────────────

def run_graphrag(query: str) -> tuple:
    t_start = time.perf_counter()

    cached = cache.get(query)
    if cached:
        elapsed_ms = (time.perf_counter() - t_start) * 1000
        return cached["result"], cached["answer"], elapsed_ms, True

    result = reason(query)
    answer = generate_graphrag_answer(query, result)
    elapsed_ms = (time.perf_counter() - t_start) * 1000
    cache.set(query, {"result": result, "answer": answer})

    return result, answer, elapsed_ms, False


# ─── Main app ─────────────────────────────────────────────────────────────────

def main():
    render_header()
    render_sidebar()

    mode = st.radio(
        "Mode",
        ["GraphRAG", "Compare RAG vs GraphRAG"],
        horizontal=True,
        label_visibility="collapsed"
    )

    st.markdown("<div style='height:1rem'></div>", unsafe_allow_html=True)

    col_input, col_btn = st.columns([5, 1])

    with col_input:
        query = st.text_input(
            "Query",
            value=st.session_state.get("query_input", ""),
            placeholder="Ask anything about tech & AI news...",
            label_visibility="collapsed",
            key="main_query"
        )

    with col_btn:
        run = st.button("RUN →", use_container_width=True)

    if "query_input" in st.session_state:
        del st.session_state["query_input"]

    if not query or not run:
        st.markdown("""
        <div style="
            text-align:center;padding:4rem 2rem;
            border:1px dashed #252535;border-radius:12px;
            margin-top:2rem;
        ">
            <div style="font-size:2.5rem;margin-bottom:1rem;">🔮</div>
            <div style="font-family:'Syne',sans-serif;font-weight:700;
                        font-size:1.1rem;color:#44445a;">
                Ask a question to begin
            </div>
            <div style="font-family:'Space Mono',monospace;font-size:0.75rem;
                        color:#333348;margin-top:0.5rem;">
                Try a sample query from the sidebar
            </div>
        </div>
        """, unsafe_allow_html=True)
        return

    date_filter = extract_date_filter(query)
    if date_filter.filter_type != "none":
        st.markdown(f"""
        <div style="
            display:inline-flex;align-items:center;gap:8px;
            background:rgba(68,136,255,0.08);
            border:1px solid rgba(68,136,255,0.3);
            border-radius:6px;padding:5px 12px;margin-bottom:1rem;
            font-family:'Space Mono',monospace;font-size:0.75rem;
        ">
            <span style="color:#4488ff;">📅</span>
            <span style="color:#4488ff;">Date filter detected:</span>
            <span style="color:#88aaff;font-weight:700;">{date_filter.human_readable()}</span>
        </div>
        """, unsafe_allow_html=True)

    if mode == "GraphRAG":
        with st.spinner(""):
            result, answer, elapsed_ms, from_cache = run_graphrag(query)

        st.markdown(timing_badge(elapsed_ms, from_cache), unsafe_allow_html=True)
        st.markdown("<div style='height:1rem'></div>", unsafe_allow_html=True)

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.metric("Mode", result["mode"].split("(")[0].strip())
        with c2:
            st.metric("Graph Paths", result["stats"]["graph_paths_found"])
        with c3:
            st.metric("Vector Chunks", result["stats"]["vector_chunks_found"])
        with c4:
            st.metric("Entities Matched", result["stats"]["entities_matched"])

        st.markdown("<div style='height:1rem'></div>", unsafe_allow_html=True)

        tab1, tab2, tab3 = st.tabs(["💬 Answer", "🕸️ Graph Paths", "📄 Sources"])

        with tab1:
            render_answer(
                answer.get("answer", ""),
                answer.get("reasoning_path"),
                result.get("has_graph_evidence", False)
            )

        with tab2:
            paths = result.get("graph_paths", [])
            if paths:
                st.markdown(f"""
                <div style="font-family:'Space Mono',monospace;font-size:0.72rem;
                            color:#44445a;margin-bottom:0.75rem;letter-spacing:0.05em;">
                    {len(paths)} REASONING PATH{'S' if len(paths) != 1 else ''} FOUND
                </div>
                """, unsafe_allow_html=True)
                render_knowledge_graph(paths)
            else:
                st.markdown("""
                <div style="text-align:center;padding:2rem;color:#44445a;
                            font-family:'Space Mono',monospace;font-size:0.8rem;">
                    No graph paths found for this query.
                </div>
                """, unsafe_allow_html=True)

        with tab3:
            chunks = result.get("vector_chunks", [])
            if chunks:
                st.markdown(f"""
                <div style="font-family:'Space Mono',monospace;font-size:0.72rem;
                            color:#44445a;margin-bottom:0.75rem;letter-spacing:0.05em;">
                    {len(chunks)} RELEVANT PASSAGE{'S' if len(chunks) != 1 else ''} RETRIEVED
                </div>
                """, unsafe_allow_html=True)
                for i, chunk in enumerate(chunks):
                    render_vector_chunk(chunk, i)
            else:
                st.markdown("""
                <div style="text-align:center;padding:2rem;color:#44445a;
                            font-family:'Space Mono',monospace;font-size:0.8rem;">
                    No relevant passages found.
                </div>
                """, unsafe_allow_html=True)

    else:
        col_rag, col_graphrag = st.columns(2)

        with col_rag:
            st.markdown("""
            <div style="
                background:#1a1610;border:1px solid #3a2a10;
                border-radius:8px;padding:0.75rem 1rem;margin-bottom:1rem;
                font-family:'Space Mono',monospace;font-size:0.75rem;color:#ffaa00;
                font-weight:700;letter-spacing:0.05em;
            ">⚡ STANDARD RAG — Vector Only</div>
            """, unsafe_allow_html=True)

            with st.spinner("Running Standard RAG..."):
                t_rag      = time.perf_counter()
                chunks     = retrieve(query, top_k=5)
                rag_answer = generate_rag_answer(query, chunks)
                rag_ms     = (time.perf_counter() - t_rag) * 1000

            st.markdown(timing_badge(rag_ms, False), unsafe_allow_html=True)
            st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)
            render_answer(rag_answer.get("answer", ""))

            st.markdown("""
            <div style="
                background:#1f1f0f;border:1px solid #333310;
                border-radius:6px;padding:0.75rem 1rem;
                font-family:'Space Mono',monospace;font-size:0.75rem;color:#555530;
            ">
                🔗 Reasoning path: <span style="color:#ff4466;">NONE</span>
                — Standard RAG cannot show reasoning
            </div>
            """, unsafe_allow_html=True)

        with col_graphrag:
            st.markdown("""
            <div style="
                background:#0f1a10;border:1px solid #1a3a1a;
                border-radius:8px;padding:0.75rem 1rem;margin-bottom:1rem;
                font-family:'Space Mono',monospace;font-size:0.75rem;color:#00ff88;
                font-weight:700;letter-spacing:0.05em;
            ">🔮 GRAPHRAG — Graph + Vector</div>
            """, unsafe_allow_html=True)

            with st.spinner("Running GraphRAG..."):
                result, answer, gr_ms, from_cache = run_graphrag(query)

            st.markdown(timing_badge(gr_ms, from_cache), unsafe_allow_html=True)
            st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)
            render_answer(
                answer.get("answer", ""),
                answer.get("reasoning_path"),
                result.get("has_graph_evidence", False)
            )

            # Show top graph path in compare mode
            if result.get("graph_paths"):
                render_graph_path(result["graph_paths"][0], 0)


if __name__ == "__main__":
    main()
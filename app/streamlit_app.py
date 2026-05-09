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

/* ── Root variables ── */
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

/* ── Global ── */
.stApp {
    background: var(--bg-primary);
    font-family: 'Syne', sans-serif;
    color: var(--text-primary);
}

/* ── Hide Streamlit chrome ── */
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding: 2rem 2rem 4rem; max-width: 1400px; }

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: var(--bg-secondary) !important;
    border-right: 1px solid var(--border);
}
[data-testid="stSidebar"] * { color: var(--text-primary) !important; }

/* ── Custom scrollbar ── */
::-webkit-scrollbar { width: 4px; }
::-webkit-scrollbar-track { background: var(--bg-primary); }
::-webkit-scrollbar-thumb { background: var(--border-bright); border-radius: 2px; }

/* ── Input ── */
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

/* ── Buttons ── */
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

/* ── Tabs ── */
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

/* ── Metrics ── */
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

/* ── Expander ── */
[data-testid="stExpander"] {
    background: var(--bg-card);
    border: 1px solid var(--border) !important;
    border-radius: 8px;
}

/* ── Divider ── */
hr { border-color: var(--border) !important; }

/* ── Select box ── */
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


def render_graph_path(path: dict, index: int):
    hop_color  = "#00ff88" if path["hops"] == 1 else "#4488ff" if path["hops"] == 2 else "#ffaa00"
    nodes      = path.get("nodes", [])
    relations  = path.get("relations", [])

    # Build visual chain
    chain_html = ""
    for i, node in enumerate(nodes):
        chain_html += f'<span style="color:#e8e8f0;font-weight:600;">{node}</span>'
        if i < len(relations):
            chain_html += f' <span style="color:#44445a;">→</span> <span style="color:#4488ff;font-style:italic;">{relations[i]}</span> <span style="color:#44445a;">→</span> '

    source = path["sources"][0][:70] if path.get("sources") else "—"

    st.markdown(f"""
    <div style="
        background:#1c1c28;
        border:1px solid #252535;
        border-left:3px solid {hop_color};
        border-radius:0 8px 8px 0;
        padding:0.9rem 1.2rem;
        margin-bottom:0.5rem;
    ">
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.5rem;">
            <span style="
                background:{hop_color}22;color:{hop_color};
                border:1px solid {hop_color}44;border-radius:4px;
                padding:2px 8px;font-family:'Space Mono',monospace;
                font-size:0.7rem;font-weight:700;
            ">{path['hops']}-HOP</span>
            <span style="color:#44445a;font-family:'Space Mono',monospace;font-size:0.7rem;">
                score: {path['score']:.3f}
            </span>
        </div>
        <div style="font-family:'Space Mono',monospace;font-size:0.82rem;line-height:1.6;margin-bottom:0.5rem;">
            {chain_html}
        </div>
        <div style="color:#555570;font-size:0.72rem;font-family:'Space Mono',monospace;">
            📄 {source}
        </div>
    </div>
    """, unsafe_allow_html=True)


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

        # Cache stats
        stats = cache.stats()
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

        # Cache controls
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
    """
    Run full GraphRAG pipeline with cache check.
    Returns (result, answer, elapsed_ms, from_cache).
    """
    t_start = time.perf_counter()

    # Check semantic cache
    cached = cache.get(query)
    if cached:
        elapsed_ms = (time.perf_counter() - t_start) * 1000
        return cached["result"], cached["answer"], elapsed_ms, True

    # Cache miss — run pipeline
    result = reason(query)
    answer = generate_graphrag_answer(query, result)

    elapsed_ms = (time.perf_counter() - t_start) * 1000

    # Store in cache
    cache.set(query, {"result": result, "answer": answer})

    return result, answer, elapsed_ms, False


# ─── Main app ─────────────────────────────────────────────────────────────────

def main():
    render_header()
    render_sidebar()

    # ── Mode selector ─────────────────────────────────────────────────────────
    mode = st.radio(
        "Mode",
        ["GraphRAG", "Compare RAG vs GraphRAG"],
        horizontal=True,
        label_visibility="collapsed"
    )

    st.markdown("<div style='height:1rem'></div>", unsafe_allow_html=True)

    # ── Query input ───────────────────────────────────────────────────────────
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

    # Clear sample query after use
    if "query_input" in st.session_state:
        del st.session_state["query_input"]

    if not query or not run:
        # Show empty state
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

    # ── Date filter indicator ─────────────────────────────────────────────────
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

    # ── Run pipeline ──────────────────────────────────────────────────────────
    if mode == "GraphRAG":
        with st.spinner(""):
            result, answer, elapsed_ms, from_cache = run_graphrag(query)

        # Timing badge
        st.markdown(timing_badge(elapsed_ms, from_cache), unsafe_allow_html=True)
        st.markdown("<div style='height:1rem'></div>", unsafe_allow_html=True)

        # Stats row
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

        # Main content tabs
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
                for i, path in enumerate(paths[:8]):
                    render_graph_path(path, i)
            else:
                st.markdown("""
                <div style="text-align:center;padding:2rem;color:#44445a;
                            font-family:'Space Mono',monospace;font-size:0.8rem;">
                    No graph paths found for this query.<br>
                    Entities may not exist in the knowledge graph yet.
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
        # ── Compare mode ──────────────────────────────────────────────────────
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
                t_rag = time.perf_counter()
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

            # Show top graph path
            if result.get("graph_paths"):
                top = result["graph_paths"][0]
                render_graph_path(top, 0)


if __name__ == "__main__":
    main()
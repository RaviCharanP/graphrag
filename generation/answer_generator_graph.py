"""
answer_generator.py
-------------------
Generates answers using Groq LLM.
Supports two modes:
  - Standard RAG: vector chunks only
  - GraphRAG: graph paths + vector chunks combined

Always shows reasoning path when graph evidence is available.
"""

import os
import sys
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

from dotenv import load_dotenv
from groq import Groq

load_dotenv()

groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))
MODEL       = "llama-3.1-8b-instant"


def generate_rag_answer(query: str, chunks: list) -> dict:
    """
    Standard RAG answer — vector chunks only.
    Used for baseline comparison.
    """
    if not chunks:
        return {
            "answer":         "No relevant information found.",
            "reasoning_path": None,
            "sources":        [],
            "mode":           "Standard RAG"
        }

    context_parts = []
    for i, chunk in enumerate(chunks):
        context_parts.append(
            f"[{i+1}] {chunk['title']}\n"
            f"Source: {chunk['source']} | Date: {chunk['date']}\n"
            f"{chunk['text']}"
        )
    context = "\n\n".join(context_parts)

    prompt = f"""You are a news analysis assistant.
Answer the question using ONLY the sources below.
Cite sources inline using [1], [2] etc.
If sources lack information, say so clearly.

QUESTION: {query}

SOURCES:
{context}

ANSWER:"""

    response = groq_client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.1,
        max_tokens=500
    )

    return {
        "answer":         response.choices[0].message.content.strip(),
        "reasoning_path": None,
        "sources":        [{"title": c["title"], "source": c["source"]} for c in chunks],
        "mode":           "Standard RAG"
    }


def generate_graphrag_answer(query: str, reasoning_context: dict) -> dict:
    """
    GraphRAG answer — combines graph paths + vector chunks.
    Shows explicit reasoning path in output.
    """
    graph_paths   = reasoning_context.get("graph_paths",   [])
    vector_chunks = reasoning_context.get("vector_chunks", [])
    has_graph     = reasoning_context.get("has_graph_evidence",  False)
    has_vector    = reasoning_context.get("has_vector_evidence", False)


    if not has_graph and not has_vector:
        return {
            "answer":         "No relevant information found in knowledge graph or document corpus.",
            "reasoning_path": None,
            "sources":        [],
            "mode":           "GraphRAG — no evidence"
        }

    # Build graph section
    graph_section = ""
    if has_graph:
        path_lines = []
        for i, path in enumerate(graph_paths[:5]):
            path_lines.append(f"  Path {i+1}: {path['chain']}")
        graph_section = "KNOWLEDGE GRAPH PATHS:\n" + "\n".join(path_lines)

    # Build vector section
    vector_section = ""
    if has_vector:
        chunk_lines = []
        for i, chunk in enumerate(vector_chunks[:4]):
            chunk_lines.append(
                f"[{i+1}] {chunk['title'][:60]}\n"
                f"    Source: {chunk.get('source', 'Unknown')} | Date: {chunk.get('date', 'Unknown')}\n"
                f"    {chunk['text'][:250]}..."
            )
        vector_section = "SUPPORTING PASSAGES:\n" + "\n\n".join(chunk_lines)

    # Combined prompt
    prompt = f"""You are an intelligent news analysis assistant with access to a knowledge graph and document corpus.

Answer the question using the evidence below.
When graph paths are available, use them to show indirect relationships between entities.
Cite document sources inline using [1], [2] etc.
If evidence is insufficient, say so clearly.

QUESTION: {query}

{graph_section}

{vector_section}

INSTRUCTIONS:
1. Answer directly and factually
2. if graph path reveal indirect connections, explain them clearly
3. Cite document sources with [1], [2] etc
4. After your answer wite "REASONING PATH:" followed by the graph chain you used
5. keep answer to 4-6 sentences maximum

ANSWER:"""

    response = groq_client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.1,
        max_tokens=600
    )

    answer_text = response.choices[0].message.content.strip()

    # Extract reasoning path from answer if present
    reasoning_path = None
    if "REASONING PATH:" in answer_text:
        parts          = answer_text.split("REASONING PATH:")
        answer_text    = parts[0].strip()
        reasoning_path = parts[1].strip() if len(parts) > 1 else None

    # If no reasoning path in answer but graph paths exist — use best path
    

    if not reasoning_path and graph_paths:
        reasoning_path = graph_paths[0]["chain"]

    return {
        "answer":         answer_text,
        "reasoning_path": reasoning_path,
        "sources":        reasoning_context.get("all_sources", []),
        "mode":           reasoning_context.get("mode", "GraphRAG"),
        "graph_paths":    graph_paths,
        "matched_nodes":  reasoning_context.get("matched_nodes", [])
    }

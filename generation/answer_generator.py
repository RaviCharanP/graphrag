"""
answer_generator.py
-------------------
Generates answers using Groq LLM based on retrieved chunks.

v2 fixes:
- Inline citation instructions [1], [2] etc
- Cleaner prompt structure
- Explicit instruction to say when sources are insufficient
"""

import os
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))
MODEL       = "llama-3.1-8b-instant"


def build_context(chunks: list) -> str:
    parts = []
    for i, chunk in enumerate(chunks):
        parts.append(
            f"[{i+1}] {chunk['title']}\n"
            f"Source: {chunk['source']} | Date: {chunk['date']}\n"
            f"{chunk['text']}"
        )
    return "\n\n".join(parts)


def generate_answer(query: str, chunks: list) -> dict:
    if not chunks:
        return {
            "answer":  "No relevant information found in the corpus.",
            "sources": []
        }

    context = build_context(chunks)

    prompt = f"""You are an intelligent news analysis assistant specialising in tech and AI industry news.

Answer the question using ONLY the numbered sources provided below.
Do NOT use any external knowledge or information not present in the sources.

QUESTION:
{query}

SOURCES:
{context}

INSTRUCTIONS:
1. Answer directly and factually based on the sources only
2. Cite sources inline using [1], [2], [3] etc after each claim
3. If multiple sources support a claim, cite all of them e.g. [1][2]
4. If the sources do not contain sufficient information, state clearly:
   "The available sources do not contain sufficient information to answer this question fully."
5. Keep your answer concise — 3 to 5 sentences maximum
6. End with a "Sources used:" line listing which source numbers you cited

ANSWER:"""

    response = groq_client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.1,
        max_tokens=600
    )

    answer_text = response.choices[0].message.content.strip()

    sources = [
        {
            "index":  i + 1,
            "title":  chunk["title"],
            "source": chunk["source"],
            "date":   chunk["date"],
            "score":  chunk["score"]
        }
        for i, chunk in enumerate(chunks)
    ]

    return {
        "answer":  answer_text,
        "sources": sources
    }


if __name__ == "__main__":
    import sys
    sys.path.append(os.path.dirname(os.path.abspath(__file__)))
    from retrieval.vector_retrieval import retrieve

    query  = "What is Microsoft's relationship with OpenAI?"
    chunks = retrieve(query, top_k=5)
    result = generate_answer(query, chunks)

    print(f"Query: {query}\n")
    print(f"Answer:\n{result['answer']}\n")
    print("Sources:")
    for s in result["sources"]:
        print(f"  [{s['index']}] {s['title']} — {s['source']}")
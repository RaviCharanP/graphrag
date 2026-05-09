"""
embeddings.py
-------------
Chunks articles from MongoDB into sentence-based passages,
generates embeddings using sentence-transformers,
and stores them in Chroma vector database.

v2 fixes:
- Smaller chunk target (100-150 words) for short articles
- Lower minimum chunk size (30 words)
- Better handling of very short articles

Run after ner.py. Safe to rerun.
"""

import os
from dotenv import load_dotenv
from pymongo import MongoClient
import chromadb
from sentence_transformers import SentenceTransformer
from spacy.lang.en import English
from tqdm import tqdm

load_dotenv()

# ─── MongoDB Setup ────────────────────────────────────────────────────────────
mongo_client = MongoClient(os.getenv("MONGODB_URI"))
db           = mongo_client["graphrag"]
collection   = db["articles"]

# ─── Chroma Setup ─────────────────────────────────────────────────────────────
chroma_client = chromadb.HttpClient(
    host=os.getenv("CHROMA_HOST", "localhost"),
    port=int(os.getenv("CHROMA_PORT", 8000))
)
COLLECTION_NAME   = "graphrag_articles"
chroma_collection = chroma_client.get_or_create_collection(
    name=COLLECTION_NAME,
    metadata={"hnsw:space": "cosine"}
)

# ─── Models ───────────────────────────────────────────────────────────────────
print("Loading models...")
embedder = SentenceTransformer("all-MiniLM-L6-v2")
nlp_sent = English()
nlp_sent.add_pipe("sentencizer")
print("Models loaded.")

# ─── Chunking Config ──────────────────────────────────────────────────────────
MIN_CHUNK_WORDS   = 50    # Lower threshold for short articles
MAX_CHUNK_WORDS   = 150   # Smaller chunks — better for short articles
OVERLAP_SENTENCES = 2

ARTICLE_BATCH    = 50
EMBED_BATCH_SIZE = 100


def split_into_sentences(text: str) -> list:
    doc   = nlp_sent(text[:6000])
    sents = [s.text.strip() for s in doc.sents]
    return [s for s in sents if len(s.split()) >= 4]


def chunk_sentences(sentences: list) -> list:
    if not sentences:
        return []

    # If article is very short — return as single chunk
    total_words = sum(len(s.split()) for s in sentences)
    if total_words < MAX_CHUNK_WORDS:
        full_text = " ".join(sentences)
        if len(full_text.split()) >= MIN_CHUNK_WORDS:
            return [full_text]
        return []

    chunks        = []
    current       = []
    current_words = 0

    for sent in sentences:
        sent_words = len(sent.split())
        current.append(sent)
        current_words += sent_words

        if current_words >= MAX_CHUNK_WORDS:
            chunk_text = " ".join(current)
            if len(chunk_text.split()) >= MIN_CHUNK_WORDS:
                chunks.append(chunk_text)
            current       = current[-OVERLAP_SENTENCES:] if OVERLAP_SENTENCES > 0 else []
            current_words = sum(len(s.split()) for s in current)

    # Last chunk
    if current:
        chunk_text = " ".join(current)
        if len(chunk_text.split()) >= MIN_CHUNK_WORDS:
            chunks.append(chunk_text)

    return chunks


def process_article(article: dict) -> list:
    article_id = str(article["_id"])
    content    = article.get("content", "")
    title      = article.get("title", "")
    source     = article.get("source", "")

    date_info = article.get("published_date")
    if date_info and isinstance(date_info, dict):
        date_str = f"{date_info.get('year','')}-{str(date_info.get('month','')).zfill(2)}-{str(date_info.get('day','')).zfill(2)}"
    else:
        date_str = "unknown"

    sentences = split_into_sentences(content)
    chunks    = chunk_sentences(sentences)

    if not chunks:
        return []

    return [
        {
            "id":   f"{article_id}_chunk_{i}",
            "text": chunk_text,
            "metadata": {
                "article_id":   article_id,
                "title":        title[:200],
                "source":       source[:100],
                "chunk_index":  i,
                "total_chunks": len(chunks),
                "date":         date_str,
                "word_count":   len(chunk_text.split())
            }
        }
        for i, chunk_text in enumerate(chunks)
    ]


def embed_and_store(chunk_dicts: list) -> int:
    if not chunk_dicts:
        return 0

    texts      = [c["text"]     for c in chunk_dicts]
    ids        = [c["id"]       for c in chunk_dicts]
    metadata   = [c["metadata"] for c in chunk_dicts]

    embeddings = embedder.encode(
        texts,
        batch_size=EMBED_BATCH_SIZE,
        show_progress_bar=False,
        convert_to_numpy=True
    ).tolist()

    chroma_collection.add(
        ids        = ids,
        documents  = texts,
        embeddings = embeddings,
        metadatas  = metadata
    )
    return len(chunk_dicts)


def main():
    print("=" * 60)
    print("GraphRAG - Vector Embeddings Pipeline v2")
    print("=" * 60)

    total_pending = collection.count_documents({
        "processing_status.embedded": False
    })

    print(f"\n📄 Articles pending : {total_pending}")
    print(f"📊 Chunks in Chroma : {chroma_collection.count()}")

    if total_pending == 0:
        print("✅ All articles already embedded.")
        print_stats()
        return

    total_chunks_stored = 0
    total_articles_done = 0
    chunk_counts        = []

    progress = tqdm(total=total_pending, desc="Embedding", unit=" articles")

    while True:
        articles = list(
            collection.find(
                {"processing_status.embedded": False},
                {"_id": 1, "content": 1, "title": 1, "source": 1, "published_date": 1}
            ).limit(ARTICLE_BATCH)
        )

        if not articles:
            break

        all_chunks        = []
        article_chunk_map = {}

        for article in articles:
            article_id  = str(article["_id"])
            chunk_dicts = process_article(article)
            all_chunks.extend(chunk_dicts)
            article_chunk_map[article_id] = [c["id"] for c in chunk_dicts]
            chunk_counts.append(len(chunk_dicts))

        if all_chunks:
            try:
                existing     = chroma_collection.get(ids=[c["id"] for c in all_chunks])
                existing_ids = set(existing["ids"])
            except Exception:
                existing_ids = set()

            new_chunks = [c for c in all_chunks if c["id"] not in existing_ids]
            if new_chunks:
                total_chunks_stored += embed_and_store(new_chunks)

        for article in articles:
            article_id = str(article["_id"])
            collection.update_one(
                {"_id": article["_id"]},
                {"$set": {
                    "processing_status.embedded": True,
                    "chunks": article_chunk_map.get(article_id, [])
                }}
            )
            total_articles_done += 1

        progress.update(len(articles))

    progress.close()

    print("\n" + "=" * 60)
    print("✅ Embeddings Complete")
    print("=" * 60)
    print(f"  Articles processed  : {total_articles_done}")
    print(f"  Chunks stored       : {total_chunks_stored}")

    if chunk_counts:
        avg = sum(chunk_counts) / len(chunk_counts)
        print(f"  Avg chunks/article  : {avg:.1f}")
        print(f"  Max chunks          : {max(chunk_counts)}")
        print(f"  Min chunks          : {min(chunk_counts)}")

    print(f"  Total in Chroma     : {chroma_collection.count()}")
    print("=" * 60)
    print_stats()


def print_stats():
    count = chroma_collection.count()
    print(f"\n📊 Chroma Stats:")
    print(f"  Collection   : {COLLECTION_NAME}")
    print(f"  Total chunks : {count}")
    print(f"  Embedding dim: 384 (all-MiniLM-L6-v2)")


if __name__ == "__main__":
    main()
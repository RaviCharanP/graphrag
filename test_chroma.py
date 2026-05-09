import chromadb

# Connect to local Chroma DB
client = chromadb.HttpClient(host="localhost", port=8000)

# List all collections
collections = client.list_collections()

if not collections:
    print("❌ No collections found in Chroma")
else:
    print(f"✅ Found {len(collections)} collection(s)\n")

    for col in collections:
        print(f"📦 Collection: {col.name}")

        # Get collection object
        collection = client.get_collection(col.name)

        # Count documents
        count = collection.count()
        print(f"   Documents: {count}")

        # Fetch some sample records
        if count > 0:
            sample = collection.peek(limit=3)

            print("   Sample IDs:")
            print(sample.get("ids"))

            print("   Sample Documents:")
            docs = sample.get("documents")

            if docs:
                for i, doc in enumerate(docs, 1):
                    print(f"   [{i}] {doc[:200]}...\n")

        print("-" * 50)
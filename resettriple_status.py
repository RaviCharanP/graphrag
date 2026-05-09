from pymongo import MongoClient

# Connect to MongoDB
client = MongoClient("mongodb://localhost:27017")

# Select database and collection
db = client["graphrag"]
collection = db["articles"]

# Reset processing flag
result = collection.update_many(
    {},
    {
        "$set": {
            "processing_status.graph_inserted_from_triples": False
        }
    }
)

print(f"Reset {result.modified_count} articles for graph rebuild")
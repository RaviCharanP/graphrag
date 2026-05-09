from pymongo import MongoClient


def reset_articles():
    client = MongoClient("mongodb://localhost:27017")

    db = client["graphrag"]
    collection = db["articles"]

    result = collection.update_many(
        {},
        {
            "$set": {
                "processing_status.embedded": False,
                "chunks": []
            }
        }
    )

    print(f"Reset {result.modified_count} articles")


if __name__ == "__main__":
    reset_articles()
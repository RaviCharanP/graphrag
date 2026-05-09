from pymongo import MongoClient

# Connect to MongoDB
client = MongoClient("mongodb://localhost:27017")

# Access database
db = client["graphrag"]

# Fetch articles
articles = list(
    db["articles"].find(
        {"data_source": "rss_2026"},
        {"title": 1, "published_date": 1, "source": 1}
    ).limit(10)
)

# Print formatted output
for article in articles:
    date_info = article.get("published_date", {})

    year = date_info.get("year", "?")
    month = str(date_info.get("month", "?")).zfill(2)
    day = str(date_info.get("day", "?")).zfill(2)

    source = article.get("source", "?")
    title = article.get("title", "")[:50]

    print(f"{year}-{month}-{day} | {source:<25} | {title}")

# Close connection
client.close()
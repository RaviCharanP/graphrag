from pymongo import MongoClient
from pprint import pprint

# Connect to MongoDB
client = MongoClient('mongodb://localhost:27017')
db = client['graphrag']

# Fetch 5 full documents (no projection = full article)
articles = db['articles'].find().limit(5)

print("\nFetching 5 full articles:\n")
print("─" * 80)

for i, article in enumerate(articles, start=1):
    print(f"\nArticle {i}:")
    pprint(article)  # prints full document nicely
    print("─" * 80)
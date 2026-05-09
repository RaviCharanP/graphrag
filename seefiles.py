from pymongo import MongoClient

client = MongoClient('mongodb://localhost:27017')
db     = client['graphrag']

total    = db['articles'].count_documents({})
articles = db['articles'].find({}, {"title": 1, "source": 1, "data_source": 1, "published_date": 1})

print(f"Total articles: {total}\n")
print(f"{'─'*70}")

for i, a in enumerate(articles):
    title       = a.get('title', 'No title')
    source      = a.get('source', 'unknown')
    data_source = a.get('data_source', 'cc_news')
    date        = a.get('published_date', {})
    year        = date.get('year', '????') if date else '????'
    tag         = '[RSS]' if data_source == 'rss' else '[CC ]'

    print(f"{i+1:4}. {tag} [{year}] {title[:65]}")
    if (i+1) % 50 == 0:
        print(f"{'─'*70}")

print(f"\n{'─'*70}")
print(f"Total: {total} articles")
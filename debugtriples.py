from pymongo import MongoClient

client = MongoClient('mongodb://localhost:27017')
db = client['graphrag']

print("=" * 60)
print("Articles WITH triples (sample 5):")
print("=" * 60)

articles_with = list(db['articles'].find(
    {"triples": {"$ne": []}},
    {"title": 1, "triples": 1}
).limit(5))

if not articles_with:
    print("NO articles have triples!")
else:
    for a in articles_with:
        print(f"\nTITLE: {a['title']}")
        for t in a['triples']:
            print(f"  {t['subject']} -> {t['relation']} -> {t['object']} (conf: {t['confidence']})")

print("\n" + "=" * 60)
print("Sample article WITH 0 triples:")
print("=" * 60)

zero = db['articles'].find_one({"triples": []})
if zero:
    print(f"TITLE: {zero['title']}")
    print(f"CONTENT:\n{zero['content'][:800]}")
else:
    print("No zero-triple articles found.")

print("\n" + "=" * 60)
print("Stats:")
print("=" * 60)
total        = db['articles'].count_documents({})
with_triples = db['articles'].count_documents({"triples": {"$ne": []}})
zero_triples = db['articles'].count_documents({"triples": []})
print(f"  Total articles    : {total}")
print(f"  With triples      : {with_triples}")
print(f"  Zero triples      : {zero_triples}")
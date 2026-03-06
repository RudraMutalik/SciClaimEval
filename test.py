import json
from collections import Counter

with open("sciclaimeval-test-data/data/test_task1_release.json", encoding="utf-8") as f:
    data = json.load(f)

# Count how many times each claim text appears
claim_counts = Counter(entry["claim"] for entry in data)

# Any claim text appearing != 2 is a concern
singletons = {text: n for text, n in claim_counts.items() if n == 1}
triples_plus = {text: n for text, n in claim_counts.items() if n > 2}
valid_pairs = {text: n for text, n in claim_counts.items() if n == 2}

print(f"Total entries: {len(data)}")
print(f"Unique claim texts: {len(claim_counts)}")
print(f"Exact pairs (count=2): {len(valid_pairs)}")
print(f"Singletons (count=1): {len(singletons)}")
print(f"Triples+ (count>2): {len(triples_plus)}")

if triples_plus:
    print("\n⚠ COLLISION RISK — these claim texts appear >2 times:")
    for text, n in triples_plus.items():
        print(f"  [{n}x] {text[:80]}...")

if singletons:
    print(f"\nUnpaired claims ({len(singletons)}):")
    for text in list(singletons)[:5]:
        print(f"  {text[:80]}...")
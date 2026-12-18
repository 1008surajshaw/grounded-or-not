"""Score the checker against hand-labelled claims: python evaluate.py"""
import json
from collections import Counter
from checker import Reference, check_claim

LABELS = ["SUPPORTED", "PARTIAL", "UNSUPPORTED", "CONTRADICTED"]


def evaluate(path="cases/labelled.json"):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    ref = Reference(data["reference"])
    rows = [(c["claim"], c["label"], check_claim(c["claim"], ref)["verdict"]) for c in data["claims"]]
    return rows


if __name__ == "__main__":
    rows = evaluate()
    right = sum(g == p for _, g, p in rows)
    print(f"accuracy: {right}/{len(rows)} = {right / len(rows):.0%}")
    conf = Counter((g, p) for _, g, p in rows)
    print("\ngold \\ predicted   " + "  ".join(f"{l[:5]:>5}" for l in LABELS))
    for g in LABELS:
        print(f"{g:<18}" + "  ".join(f"{conf[(g, p)]:>5}" for p in LABELS))
    print("\nmisses:")
    for claim, g, p in rows:
        if g != p:
            print(f"  gold={g:<12} got={p:<12} {claim}")

"""Grounding checker: which claims in an answer does a reference document support?

Deterministic, stdlib only. Three signals are mixed per claim:
  1. word overlap      - share of the claim's content words found in an evidence window
  2. vector similarity - cosine of char-trigram TF-IDF vectors (a cheap, lexical "embedding";
                         copes with refund/refundable, not with true synonyms)
  3. number map        - every number in the claim is mapped to numbers with the SAME unit in
                         the evidence ("30 days" vs "60 days" = mismatch; "24 hours" = unmapped)
Evidence windows are 1-3 neighbouring document sentences, so a claim spanning two sentences works.

    python checker.py cases/partial.json
    python checker.py --doc policy.txt --answer "You can return items within 30 days."
"""
import argparse
import json
import math
import re
import sys
from collections import Counter

STOP = set("""a an the and or but of to in on at for from by with as is are was were be been being it its this that
these those you your we our us i they them their will would can could may might shall should do does did have has had
if then so than also any all some such per""".split())
NEGATIONS = {"not", "no", "never", "non", "cannot", "without"}
SUFFIXES = ("ability", "able", "ing", "ed", "es", "s", "ly")
NUMWORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
            "ten": 10, "twelve": 12, "fourteen": 14, "fifteen": 15, "twenty": 20, "thirty": 30, "sixty": 60,
            "ninety": 90}
MAX_WINDOW = 3
W_OVERLAP, W_VECTOR = 0.5, 0.5
SUPPORTED_AT, UNSUPPORTED_BELOW, NEGATION_MIN_OVERLAP = 0.70, 0.45, 0.75


def split_sentences(text):
    parts = re.split(r"(?<=[.!?])\s+|\n+", text.strip())
    return [p.strip() for p in parts if p.strip()]


def stem(w):
    for suf in SUFFIXES:
        if w.endswith(suf) and len(w) - len(suf) >= 4:
            return w[: -len(suf)]
    return w


def words(sentence):
    s = sentence.lower().replace("can't", "cannot").replace("won't", "will not")
    s = re.sub(r"n't\b", " not", s)
    out = []
    for w in re.findall(r"\$?\d+(?:\.\d+)?%?|[a-z]+(?:-[a-z]+)*", s):
        out.extend(p for p in w.split("-") if p) if not w[0] in "$0123456789" else out.append(w)
    return out


def content(sentence):
    """(content-word stems, is_negated)"""
    toks, neg = [], False
    for w in words(sentence):
        if w in NEGATIONS:
            neg = True
        elif w[0] in "$0123456789" or w in NUMWORDS or w in STOP:
            continue
        else:
            toks.append(stem(w))
    return toks, neg


def numbers(sentence):
    """Number map: list of (value, unit). Unit = the next word ('30 days' -> (30, 'day'), '$50' -> (50, '$'))."""
    ws = words(sentence)
    out = []
    for i, w in enumerate(ws):
        if w[0] == "$":
            out.append((float(w[1:]), "$"))
        elif w[0].isdigit():
            val, unit = float(w.rstrip("%")), ("%" if w.endswith("%") else None)
            if unit is None:
                unit = stem(ws[i + 1]) if i + 1 < len(ws) and ws[i + 1] not in STOP else ""
            out.append((val, unit))
        elif w in NUMWORDS:
            if i > 0 and ws[i - 1] in NUMWORDS and NUMWORDS[ws[i - 1]] >= 20 and NUMWORDS[w] < 10:
                continue  # second half of "twenty four", already counted
            val, nxt = NUMWORDS[w], i + 1
            if val >= 20 and nxt < len(ws) and ws[nxt] in NUMWORDS and NUMWORDS[ws[nxt]] < 10:
                val, nxt = val + NUMWORDS[ws[nxt]], nxt + 1
            unit = stem(ws[nxt]) if nxt < len(ws) and ws[nxt] not in STOP else ""
            out.append((float(val), unit))
    return out


def trigrams(tokens):
    text = " ".join(tokens)
    return Counter(text[i:i + 3] for i in range(max(len(text) - 2, 0)))


def tfidf(counter, idf):
    return {g: c * idf.get(g, 1.0) for g, c in counter.items()}


def cosine(a, b):
    dot = sum(v * b.get(g, 0.0) for g, v in a.items())
    na, nb = math.sqrt(sum(v * v for v in a.values())), math.sqrt(sum(v * v for v in b.values()))
    return dot / (na * nb) if na and nb else 0.0


def map_numbers(claim_nums, evidence_nums):
    """Return (matched, mismatched, unmapped) claim numbers against the evidence window."""
    matched, mismatched, unmapped = [], [], []
    for val, unit in claim_nums:
        same_unit = [v for v, u in evidence_nums if u == unit and unit != ""]
        if any(abs(v - val) < 1e-9 for v, _ in evidence_nums):
            matched.append((val, unit))
        elif same_unit:
            mismatched.append(((val, unit), same_unit))
        else:
            unmapped.append((val, unit))
    return matched, mismatched, unmapped


class Reference:
    def __init__(self, text):
        self.sentences = split_sentences(text)
        self.tokens = [content(s)[0] for s in self.sentences]
        self.windows = [(i, j) for i in range(len(self.sentences))
                        for j in range(i + 1, min(i + MAX_WINDOW, len(self.sentences)) + 1)]
        grams = [set(trigrams(t)) for t in self.tokens] or [set()]
        n = len(grams)
        df = Counter(g for s in grams for g in s)
        self.idf = {g: math.log((1 + n) / (1 + c)) + 1 for g, c in df.items()}

    def window_text_tokens(self, i, j):
        return [t for toks in self.tokens[i:j] for t in toks]


def check_claim(claim, ref):
    ctoks, cneg = content(claim)
    cnums = numbers(claim)
    cset, cvec = set(ctoks), tfidf(trigrams(ctoks), ref.idf)
    best = None
    for i, j in ref.windows:
        wtoks = ref.window_text_tokens(i, j)
        overlap = len(cset & set(wtoks)) / len(cset) if cset else 0.0
        sim = cosine(cvec, tfidf(trigrams(wtoks), ref.idf))
        link = W_OVERLAP * overlap + W_VECTOR * sim
        key = (round(link, 6), -(j - i))  # prefer the smaller window on ties
        if best is None or key > best[0]:
            best = (key, i, j, overlap, sim, link)
    if best is None:
        return dict(verdict="UNSUPPORTED", link=0.0, overlap=0.0, vector=0.0, evidence=None,
                    reason="reference is empty")
    _, i, j, overlap, sim, link = best
    evidence = " ".join(ref.sentences[i:j])
    # the sentence inside the window that best matches decides polarity
    main = max(range(i, j), key=lambda k: len(cset & set(ref.tokens[k])))
    sneg = content(ref.sentences[main])[1]
    matched, mismatched, unmapped = map_numbers(cnums, numbers(evidence))
    base = dict(link=round(link, 2), overlap=round(overlap, 2), vector=round(sim, 2), evidence=evidence,
                numbers={"matched": matched, "mismatched": mismatched, "unmapped": unmapped})
    if link < UNSUPPORTED_BELOW:
        return dict(base, verdict="UNSUPPORTED", evidence=None, reason="no part of the document is linked to this claim")
    if cneg != sneg and overlap >= NEGATION_MIN_OVERLAP:
        return dict(base, verdict="CONTRADICTED", reason="document says the opposite (negation differs)")
    if mismatched:
        (v, u), docvals = mismatched[0]
        return dict(base, verdict="CONTRADICTED", reason=f"claim says {v:g} {u}, document says {sorted(set(docvals))}")
    if unmapped:
        return dict(base, verdict="PARTIAL", reason=f"number(s) {[f'{v:g} {u}'.strip() for v, u in unmapped]} not in document")
    if link >= SUPPORTED_AT:
        return dict(base, verdict="SUPPORTED", reason="claim is linked to document text; numbers match")
    return dict(base, verdict="PARTIAL", reason="only part of the claim is linked to the document")


def check(reference, answer):
    ref = Reference(reference)
    return [dict(claim=c, **check_claim(c, ref)) for c in split_sentences(answer)]


def grounded_score(results):
    """Share of claims supported; PARTIAL counts half. Stated so the denominator is explicit."""
    if not results:
        return 0.0
    pts = {"SUPPORTED": 1.0, "PARTIAL": 0.5}
    return sum(pts.get(r["verdict"], 0.0) for r in results) / len(results)


OFF_TOPIC_BELOW = 0.25


def is_off_topic(results):
    """Answer-level flag: every claim is barely linked to anything in the document."""
    return bool(results) and all(r["link"] < OFF_TOPIC_BELOW for r in results)


def missing_facts(answer, required):
    """Required facts the answer leaves out (or gets wrong).
    Each fact is checked as a claim against the ANSWER; it counts as covered only if SUPPORTED."""
    ans = Reference(answer)
    out = []
    for fact in required:
        r = check_claim(fact, ans)
        if r["verdict"] != "SUPPORTED":
            out.append({"fact": fact, "status": "WRONG" if r["verdict"] == "CONTRADICTED" else "MISSING",
                        "reason": r["reason"]})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("case", nargs="?", help="JSON file with 'reference' and 'answer'")
    ap.add_argument("--doc", help="reference text file")
    ap.add_argument("--answer", help="answer text")
    ap.add_argument("--require", action="append", default=[], help="a fact the answer must contain (repeatable)")
    a = ap.parse_args()
    if a.case:
        with open(a.case, encoding="utf-8") as f:
            c = json.load(f)
        ref, ans = c["reference"], c["answer"]
        a.require = a.require or c.get("required_facts", [])
    elif a.doc and a.answer:
        with open(a.doc, encoding="utf-8") as f:
            ref, ans = f.read(), a.answer
    else:
        ap.error("give a case file, or --doc and --answer")
    res = check(ref, ans)
    for r in res:
        print(f"[{r['verdict']}] link={r['link']} (overlap {r['overlap']}, vector {r['vector']}) {r['claim']}\n    {r['reason']}"
              + (f"\n    evidence: {r['evidence']}" if r["evidence"] else ""))
    if is_off_topic(res):
        print("\nOFF TOPIC: nothing in the answer links to the document.")
    for m in missing_facts(ans, a.require):
        print(f"\n[{m['status']} FACT] {m['fact']}")
    print(f"\ngrounded score: {grounded_score(res):.2f}  (supported=1, partial=0.5, else 0; mean over claims)")


if __name__ == "__main__":
    sys.exit(main())

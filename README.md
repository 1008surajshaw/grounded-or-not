# Grounded or not

Give it a reference document and an AI answer; it says which claims in the answer the document supports.
Python 3, standard library only, no API keys.

**Live demo:** https://1008surajshaw.github.io/grounded-or-not/ (runs the same `checker.py` in the browser via Pyodide)

```
python -m unittest -v                  # run all tests (one command)
python checker.py cases/partial.json   # check one case
python evaluate.py                     # accuracy on 18 labelled claims
python checker.py --doc policy.txt --answer "..." --require "a fact the answer must include"
```

## How it works
The answer is split into sentences (claims). Each claim is linked to a window of 1-3 neighbouring document
sentences using:

1. **Word overlap**: share of the claim's content words found in the window.
2. **Vector similarity**: cosine of character-trigram TF-IDF vectors (a lexical stand-in for embeddings).
3. **Number map**: each number is matched to document numbers with the same unit (`60 days` vs `30 days`).

`link = 0.5 * overlap + 0.5 * vector`, then:

| Verdict | When |
|---|---|
| SUPPORTED | link >= 0.70 and every number matches |
| PARTIAL | part of the claim links, or a number is not in the document |
| CONTRADICTED | negation flipped, or same unit with a different number |
| UNSUPPORTED | link < 0.45: the document never says this |

Each claim prints its evidence sentence. The answer also gets a grounded score (supported 1, partial 0.5, else 0,
averaged over claims), an `OFF TOPIC` flag, and a `MISSING` / `WRONG` list for required facts.

## Cases
`cases/`: supported, unsupported, partial (in between), contradicted, off_topic, missing_facts, labelled (18 claims).

## Accuracy: 13/18 (72%)
Thresholds were not tuned to the labelled set. The misses:

| Claim | Expected | Got | Why |
|---|---|---|---|
| Refunds go back to the original payment method. | SUPPORTED | PARTIAL | paraphrase |
| Please send back unused items within 30 days. | SUPPORTED | PARTIAL | no synonyms ("send back" / "return") |
| The company pays customers for refunds. | UNSUPPORTED | PARTIAL | right words, wrong meaning |
| Gift cards expire after one year. | CONTRADICTED | PARTIAL | negation check needs high overlap |
| Phone support is available twenty four hours a day. | UNSUPPORTED | CONTRADICTED | window pulled "48 hours" from a neighbouring sentence |

18 claims I wrote myself is a rough signal, not a benchmark.

## Why this approach
Published approaches (claim decomposition with NLI or an LLM judge, e.g. RAGAS, MiniCheck, HHEM) need a model or
a paid API. The brief asked for neither, so this keeps their claim -> evidence -> verdict structure with
deterministic signals.

## What I'd change
Grow the labelled set and split it into tune/test halves, then swap the lexical vector for an entailment model,
keeping the number and negation checks as guards.

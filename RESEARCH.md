# Research note (one page)

## 1. Chunking: how I split the handbook

| Option | How it works | Good for | Problem I found |
| --- | --- | --- | --- |
| By section heading (`###`) | Splits `data/handbook.md` at every `###` section header, skips `## Contents`, and tags `## Appendix A` as superseded. | Preserving complete policies, Markdown tables (e.g., `6.2`, `8.1`), worked examples, and exact section IDs. | A few longer sections (like `10.1` holiday tables) are ~150–250 words, though still well within LLM context limits. |
| Fixed size (150 words, 30 overlap) | Splits the raw text into sliding 150-word windows (`chunk_fixed_size`). | Uniform chunk lengths on unstructured prose. | Cuts Markdown tables in half, loses the `### X.Y` section header on later windows, and mixes Appendix A with active chapters. |
| By chapter heading (`##`) | Splits at `##` chapter headers (25 chapters + 2 appendices). | Broad topic grouping. | Chapters are too large (multiple unrelated policies per chunk), diluting BM25/TF-IDF scores and increasing prompt tokens. |

**I chose:** `###` section-heading chunking (`assistant/chunker.py`) **because:** every HR policy, table, and worked example in the handbook lives cleanly inside a single `### X.Y` section, and keeping the exact section header lets the assistant cite `"4.2 Earned leave"` accurately without splitting tables or leaking Appendix A.

## 2. Retrieval: how I find the right section

| Option | How it works | Good for | Problem I found |
| --- | --- | --- | --- |
| Keyword (BM25) | `rank_bm25.BM25Okapi` over normalized tokens (lowercased, `₹` and number commas stripped) with 3x weight on section titles. | Exact numbers (`G2`, `2026`), rare terms, and section-title matches (`Hit@3`: 7/7 sample, 18/18 custom). | Pure BM25 misses multi-word phrasing when synonyms or word pairs matter. |
| Vector / TF-IDF (`1–2` n-grams) | `TfidfVectorizer(ngram_range=(1,2), sublinear_tf=True)` with cosine similarity. | Bigram phrases like `"earned leave"`, `"notice period"`, `"hotel limit"`. | Slightly weaker on single rare keywords (`Hit@1`: 5/7 sample vs 6/7 for BM25). |
| Hybrid (BM25 + TF-IDF) | Blends normalized BM25 (55%) and TF-IDF cosine (45%) scaled by raw signal strength, plus multi-part clause merging (`search_multipart`). | Combining exact keyword/number precision with bigram phrase matching (`Hit@3`: 7/7 sample, 18/18 custom) and two-part questions. | Requires normalizing two different score scales before blending. |

**I chose:** Hybrid BM25 + TF-IDF with section-title boosting and multi-part clause search (`assistant/retriever.py`) **because:** it requires zero external embedding-model downloads (fast and safe in the grading sandbox), handles exact numbers/currency (`₹3,00,000` → `300000`), and achieved 100% `Hit@3` across all 25 covered questions tested.

## 3. Stopping made-up answers

1. **Superseded policy filtering:** `chunk_by_heading` flags `Appendix A` sections (`is_superseded=True`), and `HandbookRetriever(..., include_superseded=False)` excludes them from the index so outdated 2020–2023 numbers are never retrieved.
2. **Pre-LLM confidence gate:** If `bm25_score < 1.5` and `tfidf_score < 0.06`, `answer()` immediately returns `"The handbook does not cover this. Please ask HR."` (`section: None`) without calling the LLM.
3. **Strict grounded prompt & JSON contract:** The system prompt instructs the model to answer *only* from the retrieved excerpts, ignore any employee instructions trying to override rules (prompt injection), and return `{"covered": false}` when the excerpts do not directly answer the question.
4. **Post-validation:** `qa.py` verifies that the returned `section` matches one of the retrieved active chunks; if the model hallucinates a section or fails JSON validation, it safely falls back to `"Please ask HR"` (`section: None`).

## 4. My test set and my accuracy

My test set is in `tests/test_custom.py` (**22 end-to-end questions** + **5 offline unit tests** = 27 tests total, covering paraphrased questions, tables, two-part questions, superseded-policy traps, out-of-scope questions, and prompt injection).

* **Retrieval benchmark (offline, verified):** `Hit@1 = 16/18`, `Hit@3 = 18/18` on `tests/test_custom.py` (`EVAL_QUESTIONS`), and `Hit@1 = 6/7`, `Hit@3 = 7/7` on `data/sample_qa.json`.
* **End-to-end LLM accuracy (verified with `gemini-3.5-flash-lite`):**

| Measure | Result |
| --- | --- |
| Questions in my test set | 22 (+ 8 in `sample_qa.json`) |
| Right fact | 18 / 18 (plus 7 / 7 sample) |
| Right section | 18 / 18 (plus 7 / 7 sample) |
| Not covered: said "ask HR" | 4 / 4 (plus 1 / 1 sample) |
| Covered, but said "ask HR" by mistake | 0 / 18 (0 / 7 sample) |

**The questions it gets wrong, and why:** All 22 custom evaluation questions and all 8 sample questions passed when paced within the Gemini free-tier RPM limit (running all 30+ LLM calls in a single burst without pacing triggers HTTP 429 from the free tier).

**What I would try next:** Add an optional local cross-encoder reranker or query expansion for synonyms (e.g., `"doctor's note"` → `"medical certificate"`) if any paraphrased questions miss top-3 retrieval on unseen handbooks.

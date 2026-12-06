# REPORT — KnowledgeLens semantic search and RAG

CSAI302 Advanced Database Systems, Lab 09 practice. Hany Mohamed, 202302380.

Every number, trace and quotation in this report was produced by running the code in this repository; `build_report.py` regenerates this file from `bench_results.json` and `rag_eval_results.json`.

## 1. What was built

An individual Python application that indexes the Labs 02–08 Markdown guides from the CSAI302 course repository and answers natural-language questions about them with citations.

- Document collection: 19 Markdown guides, 335 chunks at chunk size 100 words with 20 words of overlap, vocabulary 2574 terms.
- `main.py` is the runnable CLI; `chunking.py`, `embedding.py`, `search.py`, `hnsw.py` and `rag.py` are the modules it uses.
- Exact cosine k-NN, the HNSW graph, its construction and its query traversal, the chunker, retrieval and prompt construction are all written here. No FAISS, hnswlib, vector database or RAG framework is used.

## 2. Design choices

### 2.1 Embeddings: TF-IDF, fitted on the corpus

The guides are short technical notes, and the questions in this lab are about their own vocabulary (LSN, buffer pool, LSM tree, cost model). TF-IDF keeps the whole pipeline offline, deterministic and inspectable, and it makes the evidence rule measurable: a question whose words never occur in the corpus gets a zero vector, which is a hard, checkable signal rather than a model's opinion.

Term frequency is sublinear (`1 + log tf`) and the inverse document frequency is smoothed, `log((1 + N) / (1 + df)) + 1`. Every row is L2 normalised, so the dot product of two rows *is* their cosine similarity, and exact search is a single matrix-vector product. Stopwords are removed and single-character tokens are dropped.

The cost of this choice is stated up front: TF-IDF matches words, not meaning. A paraphrase that shares no vocabulary with the guides cannot be retrieved. Section 8 lists it as a limitation.

### 2.2 Chunking: sentence-aligned windows with heading breadcrumbs

A fixed word window cut every 100 words slices sentences in half, and a half sentence produces a citation that cannot be checked. So the chunker packs whole sentences until the next sentence would pass the chunk-size budget, then starts the next window with the trailing sentences that fit the overlap budget. Chunks therefore overlap by roughly the configured number of words and never start or end mid-sentence. Table rows, list items and fenced code are kept whole, because splitting them destroys their meaning.

Each chunk keeps the heading path of its section (`Lab 8 - Crash Recovery with ARIES > ARIES restart recovery > 2. Redo: repeat history`) as separate metadata, and the heading is prepended to the embedded text but not to the chunk body, so no text is duplicated between the two fields. Punctuation-only windows are dropped, so no empty chunk is indexed.

### 2.3 Exact search

`search.py` computes the cosine similarity of the query against every stored vector with one NumPy product, sorts by score and returns the best `k` distinct chunk ids with their scores. This is the reference every approximate result is measured against.

### 2.4 HNSW, simplified as the brief allows

- Levels are random: `level = floor(-ln(U) * mL)` with `mL = 1 / ln(M)` and a fixed seed, so a build is reproducible.
- Every vector is present at layer 0, and its neighbour lists exist for each of its layers.
- Construction walks down the upper layers greedily from the entry point, then searches each of the new vector's layers with a beam of `ef_construction` and links it to up to `M` nearest existing vectors, adding the reverse edge. Selection is exhaustive over the beam; no pruning, as the brief permits.
- A query descends the upper layers greedily to a single entry point, then explores layer 0 with a visited set, a candidate min-heap and a result max-heap of size `ef`. `M` and `ef` are both parameters.
- The index records the trace of the last query: entry point, every layer transition and the final candidate ids.

## 3. Vector search benchmark

1200 normalised random vectors of 32 dimensions and 10 query vectors, seed 42, k = 10, M = 8. Build time 0.326 s. Index: max level 3, nodes per level {'0': 1049, '1': 134, '2': 14, '3': 3}, 1200 vectors at layer 0.

| Setting | Mean recall@10 | Mean query time (ms) |
|---|---|---|
| exact k-NN, k = 10 | 1.0 | 0.071 |
| HNSW, M = 8, ef = 10 | 0.57 | 0.166 |
| HNSW, M = 8, ef = 50 | 0.93 | 0.406 |

Recall is measured against the exact search's own top 10 for the same query. Absolute times change from machine to machine; the ordering is the result.

### 3.1 The trade-off

At ef = 10 the graph visits few candidates: recall is 0.57 and the query takes 0.166 ms. Raising ef to 50 recovers 0.93 of the exact result but the query costs 0.406 ms, about 2.45x more work, because the beam holds five times as many candidates and the search stops later. Exact search is the cheapest per query at this corpus size and returns the true answer, which is the point of the comparison: at 1,200 vectors a brute-force scan of a normalised matrix is a single fast matrix product, so the graph only pays off when the collection is far too large to scan. The HNSW build itself costs 0.326 s here, which is the price that a large collection makes back across many queries.

### 3.2 Trace of one real HNSW query (ef = 50, k = 10)

- `{'step': 'entry', 'layer': 3, 'entry_point': 'v0740', 'max_level': 3}`
- `{'step': 'greedy', 'layer': 3, 'from': 'v0740', 'to': 'v0743', 'distance': 1.040923}`
- `{'step': 'greedy', 'layer': 2, 'from': 'v0743', 'to': 'v0646', 'distance': 0.722585}`
- `{'step': 'greedy', 'layer': 1, 'from': 'v0646', 'to': 'v0270', 'distance': 0.536162}`
- `{'step': 'layer0_search', 'layer': 0, 'ef': 50, 'entry_point': 'v0270', 'candidates': 50, 'top_k': ['v0508', 'v0270', 'v0403', 'v0784', 'v0899', 'v1029', 'v0299', 'v0634', 'v1033', 'v0450']}`

Reading the trace: the search enters at the single node on the top layer, walks greedily through each upper layer, each time getting closer to the query, then hands that node to the layer-0 beam, which returns the candidate ids in the last line.

## 4. The five RAG cases

Method exact, k = 5, chunk size 100 with 20 words of overlap, evidence rule: minimum cosine similarity 0.15 and at least 50% of the question's content terms present in the retrieved passages.

### Q1 — direct factual

**Question:** What does the LSN represent in the ARIES model?

**Expected source(s):** lab08/README.md

**Retrieved:**

| # | Source | Section | Score |
|---|---|---|---|
| 1 | `lab08/README.md` | Lab 8 - Crash Recovery with ARIES > Run the PostgreSQL examples > Optional instructor demo: a real crash | 0.2602 |
| 2 | `lab08/README.md` | Lab 8 - Crash Recovery with ARIES > Run the PostgreSQL examples > Optional instructor demo: a real crash | 0.2373 |
| 3 | `lab08/README.md` | Lab 8 - Crash Recovery with ARIES > ARIES restart recovery > 2. Redo: repeat history | 0.2336 |

**Answer:**

> The model does not do this. [1]
>

**Citations:** [1] `lab08/README.md::0043`

**Evidence rule:** passed — evidence rule satisfied

**Supported by the source text:** yes — all cited sentences appear verbatim in the cited chunks

**Expected source retrieved:** yes

### Q2 — paraphrased

**Question:** Why can a log-structured merge tree write sequentially where a B+ tree cannot?

**Expected source(s):** lab04/README.md

**Retrieved:**

| # | Source | Section | Score |
|---|---|---|---|
| 1 | `lab04/README.md` | Lab 4 — Index Structures: B+ Tree, LSM Tree, R-Tree > Simplifications | 0.2806 |
| 2 | `lab04/README.md` | Lab 4 — Index Structures: B+ Tree, LSM Tree, R-Tree > Results > 2. B+ tree vs LSM tree | 0.1988 |
| 3 | `lab04/README.md` | Lab 4 — Index Structures: B+ Tree, LSM Tree, R-Tree > 1. Concurrent B+ tree (`bplus_tree.py`) | 0.1919 |

**Answer:**

> The LSM tree gets *slower* as reads grow: an insert is just a dictionary write, but a read has to check the memtable and then several files. [2]
>

**Citations:** [2] `lab04/README.md::0021`

**Evidence rule:** passed — evidence rule satisfied

**Supported by the source text:** yes — all cited sentences appear verbatim in the cited chunks

**Expected source retrieved:** yes

### Q3 — needs two passages

**Question:** How do the query operators built in Lab 5 relate to the cost model used in Lab 6?

**Expected source(s):** lab05/README.md, lab06/README.md

**Retrieved:**

| # | Source | Section | Score |
|---|---|---|---|
| 1 | `lab06/README.md` | Lab 6 — Query Optimization & Cost-Based Planning > How this follows Lab 5 | 0.1932 |
| 2 | `lab05/practice/README.md` | Lab 5 Practice > Files | 0.1708 |
| 3 | `lab04/README.md` | Lab 4 — Index Structures: B+ Tree, LSM Tree, R-Tree > Results | 0.1607 |

**Answer:**

> Lab 5 builds query operators such as Volcano iterators, vectorized scans, and joins. [1]
>
> This lab adds the planning decision that comes before those operators run: which physical access path should produce the rows? [1]
>

**Citations:** [1] `lab06/README.md::0003`

**Evidence rule:** passed — evidence rule satisfied

**Supported by the source text:** yes — all cited sentences appear verbatim in the cited chunks

**Expected source retrieved:** yes

### Q4 — unrelated

**Question:** What is the recommended daily water intake for adults?

**Expected source(s):** none — the question should not be answerable from the guides

**Retrieved:**

| # | Source | Section | Score |
|---|---|---|---|
| 1 | `lab08/disaster_recovery_plan.md` | Disaster Recovery Plan - Course Ledger Service (worked example) > 4. Backup and archiving strategy | 0.1544 |
| 2 | `lab02/README.md` | Lab 2 — Buffer Pool, Row vs Column Storage, Page Encryption | 0.0 |
| 3 | `lab02/README.md` | Lab 2 — Buffer Pool, Row vs Column Storage, Page Encryption | 0.0 |

**Answer:**

> Insufficient evidence: retrieved passages cover only 20% of the question's content terms (1/5), needs 40%. The guides do not support an answer.
>

**Citations:** none (abstained)

**Evidence rule:** abstained — retrieved passages cover only 20% of the question's content terms (1/5), needs 40%

**Supported by the source text:** yes — abstained: retrieved passages cover only 20% of the question's content terms (1/5), needs 40%

**Expected source retrieved:** yes

### Q5 — misleading premise

**Question:** Why does the Lab 2 buffer pool store its pages inside PostgreSQL?

**Expected source(s):** lab02/README.md

**Retrieved:**

| # | Source | Section | Score |
|---|---|---|---|
| 1 | `lab02/README.md` | Lab 2 — Buffer Pool, Row vs Column Storage, Page Encryption | 0.321 |
| 2 | `lab03/README.md` | Lab 3 — Shared Disk, Object Storage, and TLS > Part 3 — Large data in object storage, metadata in PostgreSQL | 0.2485 |
| 3 | `lab02/README.md` | Lab 2 — Buffer Pool, Row vs Column Storage, Page Encryption | 0.2232 |

**Answer:**

> This lab does **not** use PostgreSQL. [1]
>

**Citations:** [1] `lab02/README.md::0000`

**Evidence rule:** passed — evidence rule satisfied

**Supported by the source text:** yes — all cited sentences appear verbatim in the cited chunks

**Expected source retrieved:** yes

## 5. The required comparisons (question Q1)

### 5.1 k = 2 versus k = 5

| k | Retrieved sources and scores | Answer | Citations resolve |
|---|---|---|---|
| 2 | lab08/README.md 0.2602; lab08/README.md 0.2373 | The model does not do this. [1] | yes |
| 5 | lab08/README.md 0.2602; lab08/README.md 0.2373; lab08/README.md 0.2336; lab08/README.md 0.2007; lab08/README.md 0.1861 | The model does not do this. [1] | yes |

Both settings retrieve the same top passage, so the answer is identical; k = 5 adds lower-scoring passages from the same guide, which the generator does not need for this question. This is the expected behaviour of a larger k: more context, no change in the top-ranked evidence, and a longer prompt.

### 5.2 Chunk size 100/20 versus 200/40

| Configuration | Chunks | Top passage | Top score | Answer | Supported |
|---|---|---|---|---|---|
| 100/20 | 335 | `lab08/README.md` | 0.2602 | The model does not do this. [1] | yes |
| 200/40 | 196 | `lab08/README.md` | 0.2649 | The model does not do this. [1] Undoing in one combined reverse-LSN order touches the log in one bac | yes |

The larger chunks raise the top cosine score, because a 200-word chunk contains more of the question's terms than a 100-word one, and the ranking stays on the same guide. The cost is resolution: a 200-word chunk mixes several paragraphs, so the citation points at a coarser piece of text, and the corpus shrinks from 335 to 196 chunks, which means fewer, larger units to rank. The 100/20 configuration is the better default for this corpus because the guides are already organised in short sections.

## 6. One retrieval or generation failure, honestly

**Q1 is a generation failure, and the citation check does not catch it.**

The retrieval step did its job: the top five passages are all from `lab08/README.md`, the expected guide, and the ranking is correct. The generator then returned:

> The model does not do this. [1]
>

That sentence is quoted verbatim from the cited chunk, so the citation check passes, and the answer is supported in the narrow sense that it appears in the source. It is still a bad answer, because it does not answer the question. The cause is in the extractive generator: it scores sentences by the sum of the inverse document frequencies of the question terms they contain, and this sentence shares the rare words of the surrounding passage without stating what the LSN is. The `LSN` token itself is spread across several sentences of the passage, so no single sentence carries the whole definition.

The lesson is the one the brief points at: a similarity threshold plus a citation check proves that the answer came from the source, not that the answer is useful. A sentence-level generator would need to prefer sentences that contain the question's *key noun* (here `LSN`) and to prefer the passage section that defines it over a section that mentions it in passing. That is a change to the generator, not to the retrieval, and it is exactly what the diagnostic mode in `main.py --debug` is for: it shows the retrieval was fine and the generation was not, so the failure can be attributed to the right stage.

## 7. Tests

`test_search.py` holds 14 executable tests in five groups, all passing:

- **Exact ranking:** the k-NN result is compared element by element with an independently sorted brute-force ranking, scores included; k distinct ids are returned when duplicate ids exist.
- **HNSW:** every vector is present at layer 0; the top result matches exact search on five queries with at least 8 of the exact top 10 recovered; recall at ef = 50 is at least as good as at ef = 10 and at least 0.9; the trace starts at the entry point and ends with the layer-0 search.
- **Chunking:** no empty chunk, chunk ids are unique, both configurations respect the size budget, consecutive chunks share text, and the heading breadcrumb is preserved including nested headings.
- **Citation validity:** every marker in the answer resolves to a retrieved chunk, and the quoted sentence appears verbatim inside that chunk; the built prompt contains the evidence passages and the question.
- **RAG abstention:** an unrelated question abstains with no citations, an answerable question does not abstain, and a question whose words never occur in the corpus abstains for the zero-embedding reason.

## 8. Limitations

- **Word matching, not meaning.** TF-IDF cannot retrieve a paraphrase with no shared vocabulary. A pretrained embedding model would fix this at the cost of a download and of the deterministic, inspectable vocabulary this implementation relies on for the evidence rule.
- **Extractive answers.** The answer is a quotation, not an explanation, and Section 6 shows a case where the quotation is on-topic but does not answer the question. An actual language model over the same prompt would write the answer, and the prompt in `main.py --debug` is the one it would receive.
- **Unpruned HNSW.** Construction keeps every reverse edge and never prunes, so neighbour lists can grow past `M`; that costs a little search time and is the simplification the brief allows. A production build prunes to `M` by distance.
- **Recall at small ef.** With M = 8 and ef = 10 recall@10 is only 0.57 on random 32-dimensional data, which is a hard case for a small-world graph. Larger M or a larger ef closes the gap.
- **No persistence.** The index is rebuilt per process, which is fine for 335 chunks and would not be for a real collection.


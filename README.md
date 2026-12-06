# KnowledgeLens — semantic search and RAG over the CSAI302 lab guides

Lab 09 practice for CSAI302 (Advanced Database Systems), Zewail City.
Student: Hany Mohamed, ID 202302380.

The application indexes the Markdown guides of Labs 02–08 from the course
repository and answers natural-language questions about them, with citations
that resolve to the passages the answer came from. It implements the vector
search from scratch: exact cosine k-NN, a simplified HNSW index, chunking,
prompt construction and an evidence rule that makes the system abstain.

## What is inside

| File | Purpose |
|---|---|
| `main.py` | Command-line application: ask a question, choose the search method, k, chunk size, overlap and the evidence rule |
| `chunking.py` | Sentence-aligned chunking with configurable size and overlap, heading breadcrumbs, no empty chunks |
| `embedding.py` | TF-IDF vectoriser (sublinear tf, smoothed idf, L2 normalised so cosine = dot product) |
| `search.py` | Exact cosine k-NN over every stored vector |
| `hnsw.py` | Simplified Hierarchical Navigable Small World index: random levels from a fixed seed, per-layer neighbour lists, greedy descent, layer-0 beam search with a visited set and a priority queue, query trace |
| `rag.py` | Retrieval, context and prompt construction, extractive answer generation with citations, evidence rule, query diagnostics |
| `benchmark.py` | Exact vs HNSW at ef = 10 and ef = 50: mean recall@10 and mean query time |
| `evaluate_rag.py` | The five evaluation questions plus the k and chunk-size comparisons |
| `rag_questions.json` | The five questions with their expected sources |
| `test_search.py` | Executable tests for exact ranking, HNSW results, chunking, citation validity and abstention |
| `REPORT.md` | Design, benchmark table, HNSW trace, the five RAG cases, comparisons and limitations |
| `data/guides/` | The Labs 02–08 Markdown guides used as the document collection |

## Getting the documents

The guides come from the course repository:

```bash
git clone https://github.com/7ossam-amir/csai302-course
```

`data/guides/` already contains a copy: every Markdown file from `labs/lab02`
through `labs/lab08`, keeping the repository layout, so `lab02/README.md`,
`lab05/practice/STUDENT_TASK.md` and so on appear as their source paths. To
rebuild that folder from a fresh clone:

```bash
mkdir -p data/guides
for n in 02 03 04 05 06 07 08; do
  mkdir -p "data/guides/lab$n"
  (cd "csai302-course/labs/lab$n" && find . -name "*.md" -exec cp --parents {} "$OLDPWD/data/guides/lab$n/" \;)
done
```

## Install and run

Only NumPy is required.

```bash
python -m pip install -r requirements.txt
```

Ask a question:

```bash
python main.py "What does the LSN represent in the ARIES model?"
```

Choose the search method, the number of passages and the diagnostics:

```bash
python main.py "How does ARIES undo a transaction?" --method hnsw --k 3 --debug
```

Change the chunking and the evidence rule:

```bash
python main.py "Why can an LSM tree write sequentially?" --chunk-size 200 --overlap 40 \
    --min-score 0.2 --min-coverage 0.5
```

`--debug` prints the ranked retrieval, the complete prompt that would be sent
to a language model, the HNSW query trace when HNSW was used, the answer and
the citations. `--json` prints the whole result as JSON. The exit code is 0
when the evidence rule passed and 1 when the system abstained, so the CLI can
be used in a script.

## Run the experiments and the tests

```bash
python benchmark.py            # vector search experiment, prints the table and the HNSW trace
python evaluate_rag.py         # the five RAG questions and the comparisons, writes rag_eval_results.json
python test_search.py          # the test suite (also works with: python -m pytest test_search.py)
```

`benchmark.py` accepts `--vectors`, `--dim`, `--queries`, `--k`, `--M` and
`--seed`; defaults are 1200 vectors, 32 dimensions, 10 queries, k = 10, M = 8,
seed 42, all fixed so a run is reproducible.

## How a question is answered

1. Every guide is split into overlapping sentence-aligned chunks that keep a
   heading breadcrumb (`Lab 2 — Buffer Pool … > Results`).
2. Chunks are embedded with TF-IDF fitted on the corpus and L2 normalised.
3. The question is embedded the same way. The top k chunks come from either
   exact cosine k-NN or the HNSW index.
4. A numbered context is built from the retrieved chunks, with the question and
   an instruction to answer only from that evidence.
5. The evidence rule runs: the question must have a non-zero embedding, the
   best chunk must reach the minimum cosine score, and the retrieved chunks
   must cover at least half of the question's content terms. Otherwise the
   system returns an explicit insufficient-evidence answer.
6. The answer is extractive: it quotes the best matching sentences from the top
   three chunks and puts a citation marker after each one. Every marker
   resolves to a chunk that was actually retrieved, and the quoted sentence
   appears verbatim inside it.

No vector database, FAISS, hnswlib or end-to-end RAG framework is used. Exact
search, the HNSW graph and its traversal, chunking, retrieval and prompt
construction are all implemented here.

## Limitations

See `REPORT.md`. In short: TF-IDF matches words, not meaning, so a paraphrase
with no shared vocabulary is missed; the HNSW graph is built without pruning;
and the extractive answer is a quotation, not a written explanation.

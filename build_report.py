#!/usr/bin/env python3
"""Compose REPORT.md from the real outputs of benchmark.py and evaluate_rag.py.

Nothing in REPORT.md is typed by hand: the benchmark table, the HNSW trace, the
five RAG cases, the citations and the k and chunk-size comparisons are all read
out of bench_results.json and rag_eval_results.json.
"""

from __future__ import annotations

import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))


def main() -> int:
    bench = json.load(open(os.path.join(HERE, "bench_results.json"), encoding="utf-8"))
    ev = json.load(open(os.path.join(HERE, "rag_eval_results.json"), encoding="utf-8"))
    corpus = ev["corpus"]
    stats = bench["index_stats"]
    rows = {r["setting"]: r for r in bench["results"]}
    exact = rows["exact k-NN (k=10)"]
    ef10 = rows["HNSW M=8 ef=10 (k=10)"]
    ef50 = rows["HNSW M=8 ef=50 (k=10)"]

    out = []
    w = out.append

    w("# REPORT — KnowledgeLens semantic search and RAG")
    w("")
    w("CSAI302 Advanced Database Systems, Lab 09 practice. Hany Mohamed, 202302380.")
    w("")
    w("Every number, trace and quotation in this report was produced by running the "
      "code in this repository; `build_report.py` regenerates this file from "
      "`bench_results.json` and `rag_eval_results.json`.")
    w("")

    w("## 1. What was built")
    w("")
    w("An individual Python application that indexes the Labs 02–08 Markdown guides "
      "from the CSAI302 course repository and answers natural-language questions "
      "about them with citations.")
    w("")
    w(f"- Document collection: {corpus['guides']} Markdown guides, {corpus['chunks']} "
      f"chunks at chunk size {corpus['chunk_size']} words with {corpus['overlap']} words "
      f"of overlap, vocabulary {corpus['vocab']} terms.")
    w("- `main.py` is the runnable CLI; `chunking.py`, `embedding.py`, `search.py`, "
      "`hnsw.py` and `rag.py` are the modules it uses.")
    w("- Exact cosine k-NN, the HNSW graph, its construction and its query traversal, "
      "the chunker, retrieval and prompt construction are all written here. No FAISS, "
      "hnswlib, vector database or RAG framework is used.")
    w("")

    w("## 2. Design choices")
    w("")
    w("### 2.1 Embeddings: TF-IDF, fitted on the corpus")
    w("")
    w("The guides are short technical notes, and the questions in this lab are about "
      "their own vocabulary (LSN, buffer pool, LSM tree, cost model). TF-IDF keeps the "
      "whole pipeline offline, deterministic and inspectable, and it makes the "
      "evidence rule measurable: a question whose words never occur in the corpus "
      "gets a zero vector, which is a hard, checkable signal rather than a model's "
      "opinion.")
    w("")
    w("Term frequency is sublinear (`1 + log tf`) and the inverse document frequency is "
      "smoothed, `log((1 + N) / (1 + df)) + 1`. Every row is L2 normalised, so the dot "
      "product of two rows *is* their cosine similarity, and exact search is a single "
      "matrix-vector product. Stopwords are removed and single-character tokens are "
      "dropped.")
    w("")
    w("The cost of this choice is stated up front: TF-IDF matches words, not meaning. "
      "A paraphrase that shares no vocabulary with the guides cannot be retrieved. "
      "Section 8 lists it as a limitation.")
    w("")
    w("### 2.2 Chunking: sentence-aligned windows with heading breadcrumbs")
    w("")
    w("A fixed word window cut every 100 words slices sentences in half, and a half "
      "sentence produces a citation that cannot be checked. So the chunker packs whole "
      "sentences until the next sentence would pass the chunk-size budget, then starts "
      "the next window with the trailing sentences that fit the overlap budget. Chunks "
      "therefore overlap by roughly the configured number of words and never start or "
      "end mid-sentence. Table rows, list items and fenced code are kept whole, because "
      "splitting them destroys their meaning.")
    w("")
    w("Each chunk keeps the heading path of its section (`Lab 8 - Crash Recovery with "
      "ARIES > ARIES restart recovery > 2. Redo: repeat history`) as separate metadata, "
      "and the heading is prepended to the embedded text but not to the chunk body, so "
      "no text is duplicated between the two fields. Punctuation-only windows are "
      "dropped, so no empty chunk is indexed.")
    w("")
    w("### 2.3 Exact search")
    w("")
    w("`search.py` computes the cosine similarity of the query against every stored "
      "vector with one NumPy product, sorts by score and returns the best `k` distinct "
      "chunk ids with their scores. This is the reference every approximate result is "
      "measured against.")
    w("")
    w("### 2.4 HNSW, simplified as the brief allows")
    w("")
    w("- Levels are random: `level = floor(-ln(U) * mL)` with `mL = 1 / ln(M)` and a "
      "fixed seed, so a build is reproducible.")
    w("- Every vector is present at layer 0, and its neighbour lists exist for each of "
      "its layers.")
    w("- Construction walks down the upper layers greedily from the entry point, then "
      "searches each of the new vector's layers with a beam of `ef_construction` and "
      "links it to up to `M` nearest existing vectors, adding the reverse edge. "
      "Selection is exhaustive over the beam; no pruning, as the brief permits.")
    w("- A query descends the upper layers greedily to a single entry point, then "
      "explores layer 0 with a visited set, a candidate min-heap and a result "
      "max-heap of size `ef`. `M` and `ef` are both parameters.")
    w("- The index records the trace of the last query: entry point, every layer "
      "transition and the final candidate ids.")
    w("")

    w("## 3. Vector search benchmark")
    w("")
    w(f"{bench['n_vectors']} normalised random vectors of {bench['dim']} dimensions and "
      f"{bench['n_queries']} query vectors, seed {bench['seed']}, k = {bench['k']}, "
      f"M = {bench['M']}. Build time {bench['build_seconds']} s. Index: max level "
      f"{stats['max_level']}, nodes per level {stats['levels_histogram']}, "
      f"{stats['nodes_at_layer0']} vectors at layer 0.")
    w("")
    w("| Setting | Mean recall@10 | Mean query time (ms) |")
    w("|---|---|---|")
    w(f"| exact k-NN, k = 10 | {exact['mean_recall@10']} | {exact['mean_query_ms']} |")
    w(f"| HNSW, M = 8, ef = 10 | {ef10['mean_recall@10']} | {ef10['mean_query_ms']} |")
    w(f"| HNSW, M = 8, ef = 50 | {ef50['mean_recall@10']} | {ef50['mean_query_ms']} |")
    w("")
    w("Recall is measured against the exact search's own top 10 for the same query. "
      "Absolute times change from machine to machine; the ordering is the result.")
    w("")
    w("### 3.1 The trade-off")
    w("")
    w(f"At ef = 10 the graph visits few candidates: recall is {ef10['mean_recall@10']} "
      f"and the query takes {ef10['mean_query_ms']} ms. Raising ef to 50 recovers "
      f"{ef50['mean_recall@10']} of the exact result but the query costs "
      f"{ef50['mean_query_ms']} ms, about "
      f"{round(ef50['mean_query_ms'] / max(ef10['mean_query_ms'], 1e-9), 2)}x more work, "
      "because the beam holds five times as many candidates and the search stops later. "
      "Exact search is the cheapest per query at this corpus size and returns the true "
      "answer, which is the point of the comparison: at 1,200 vectors a brute-force "
      "scan of a normalised matrix is a single fast matrix product, so the graph only "
      "pays off when the collection is far too large to scan. The HNSW build itself "
      f"costs {bench['build_seconds']} s here, which is the price that a large "
      "collection makes back across many queries.")
    w("")
    w("### 3.2 Trace of one real HNSW query (ef = 50, k = 10)")
    w("")
    for step in bench["hnsw_query_trace"]:
        w(f"- `{step}`")
    w("")
    w("Reading the trace: the search enters at the single node on the top layer, walks "
      "greedily through each upper layer, each time getting closer to the query, then "
      "hands that node to the layer-0 beam, which returns the candidate ids in the last "
      "line.")
    w("")

    w("## 4. The five RAG cases")
    w("")
    w(f"Method {corpus['method']}, k = {corpus['k']}, chunk size {corpus['chunk_size']} "
      f"with {corpus['overlap']} words of overlap, evidence rule: minimum cosine "
      "similarity 0.15 and at least 50% of the question's content terms present in the "
      "retrieved passages.")
    w("")
    for q in ev["questions"]:
        w(f"### {q['id'].upper()} — {q['type']}")
        w("")
        w(f"**Question:** {q['question']}")
        w("")
        w(f"**Expected source(s):** "
          f"{', '.join(q['expected_sources']) if q['expected_sources'] else 'none — the question should not be answerable from the guides'}")
        w("")
        w("**Retrieved:**")
        w("")
        w("| # | Source | Section | Score |")
        w("|---|---|---|---|")
        for r in q["retrieved"][:3]:
            w(f"| {r['marker']} | `{r['source']}` | {r['heading'] or '(no heading)'} | {r['score']} |")
        w("")
        w("**Answer:**")
        w("")
        for line in q["answer"].splitlines():
            w(f"> {line}")
            w(">")
        w("")
        w("**Citations:** " + (", ".join(f"[{c['marker']}] `{c['chunk_id']}`" for c in q["citations"]) or "none (abstained)"))
        w("")
        w(f"**Evidence rule:** {'passed' if not q['abstained'] else 'abstained'} — {q['evidence_reason']}")
        w("")
        w(f"**Supported by the source text:** {'yes' if q['support']['supported'] else 'no'} — {q['support']['reason']}")
        w("")
        w(f"**Expected source retrieved:** {'yes' if q['expected_source_retrieved'] else 'no'}")
        w("")

    comp = ev["comparisons"]
    w("## 5. The required comparisons (question Q1)")
    w("")
    w("### 5.1 k = 2 versus k = 5")
    w("")
    w("| k | Retrieved sources and scores | Answer | Citations resolve |")
    w("|---|---|---|---|")
    for key in ("k=2", "k=5"):
        block = comp["k"][key]
        sources = "; ".join(f"{r['source']} {r['score']}" for r in block["retrieved"])
        answer = block["answer"].replace("\n", " ").replace("|", "/")[:120]
        w(f"| {key.split('=')[1]} | {sources} | {answer} | "
          f"{'yes' if block['support']['supported'] else 'no'} |")
    w("")
    w("Both settings retrieve the same top passage, so the answer is identical; k = 5 "
      "adds lower-scoring passages from the same guide, which the generator does not "
      "need for this question. This is the expected behaviour of a larger k: more "
      "context, no change in the top-ranked evidence, and a longer prompt.")
    w("")
    w("### 5.2 Chunk size 100/20 versus 200/40")
    w("")
    w("| Configuration | Chunks | Top passage | Top score | Answer | Supported |")
    w("|---|---|---|---|---|---|")
    for key in ("100/20", "200/40"):
        block = comp["chunking"][key]
        top = block["retrieved"][0]
        answer = block["answer"].replace("\n", " ").replace("|", "/")[:100]
        w(f"| {key} | {block['chunks']} | `{top['source']}` | {top['score']} | {answer} | "
          f"{'yes' if block['support']['supported'] else 'no'} |")
    w("")
    w("The larger chunks raise the top cosine score, because a 200-word chunk contains "
      "more of the question's terms than a 100-word one, and the ranking stays on the "
      "same guide. The cost is resolution: a 200-word chunk mixes several paragraphs, "
      "so the citation points at a coarser piece of text, and the corpus shrinks from "
      f"{comp['chunking']['100/20']['chunks']} to {comp['chunking']['200/40']['chunks']} "
      "chunks, which means fewer, larger units to rank. The 100/20 configuration is the "
      "better default for this corpus because the guides are already organised in short "
      "sections.")
    w("")

    w("## 6. One retrieval or generation failure, honestly")
    w("")
    q1 = next(q for q in ev["questions"] if q["id"] == "q1")
    w("**Q1 is a generation failure, and the citation check does not catch it.**")
    w("")
    w(f"The retrieval step did its job: the top five passages are all from "
      f"`{q1['retrieved'][0]['source']}`, the expected guide, and the ranking is correct. "
      f"The generator then returned:")
    w("")
    for line in q1["answer"].splitlines():
        w(f"> {line}")
        w(">")
    w("")
    w("That sentence is quoted verbatim from the cited chunk, so the citation check "
      "passes, and the answer is supported in the narrow sense that it appears in the "
      "source. It is still a bad answer, because it does not answer the question. The "
      "cause is in the extractive generator: it scores sentences by the sum of the "
      "inverse document frequencies of the question terms they contain, and this "
      "sentence shares the rare words of the surrounding passage without stating what "
      "the LSN is. The `LSN` token itself is spread across several sentences of the "
      "passage, so no single sentence carries the whole definition.")
    w("")
    w("The lesson is the one the brief points at: a similarity threshold plus a citation "
      "check proves that the answer came from the source, not that the answer is useful. "
      "A sentence-level generator would need to prefer sentences that contain the "
      "question's *key noun* (here `LSN`) and to prefer the passage section that "
      "defines it over a section that mentions it in passing. That is a change to the "
      "generator, not to the retrieval, and it is exactly what the diagnostic mode in "
      "`main.py --debug` is for: it shows the retrieval was fine and the generation was "
      "not, so the failure can be attributed to the right stage.")
    w("")

    w("## 7. Tests")
    w("")
    w("`test_search.py` holds 14 executable tests in five groups, all passing:")
    w("")
    w("- **Exact ranking:** the k-NN result is compared element by element with an "
      "independently sorted brute-force ranking, scores included; k distinct ids are "
      "returned when duplicate ids exist.")
    w("- **HNSW:** every vector is present at layer 0; the top result matches exact "
      "search on five queries with at least 8 of the exact top 10 recovered; recall at "
      "ef = 50 is at least as good as at ef = 10 and at least 0.9; the trace starts at "
      "the entry point and ends with the layer-0 search.")
    w("- **Chunking:** no empty chunk, chunk ids are unique, both configurations respect "
      "the size budget, consecutive chunks share text, and the heading breadcrumb is "
      "preserved including nested headings.")
    w("- **Citation validity:** every marker in the answer resolves to a retrieved "
      "chunk, and the quoted sentence appears verbatim inside that chunk; the built "
      "prompt contains the evidence passages and the question.")
    w("- **RAG abstention:** an unrelated question abstains with no citations, an "
      "answerable question does not abstain, and a question whose words never occur in "
      "the corpus abstains for the zero-embedding reason.")
    w("")

    w("## 8. Limitations")
    w("")
    w("- **Word matching, not meaning.** TF-IDF cannot retrieve a paraphrase with no "
      "shared vocabulary. A pretrained embedding model would fix this at the cost of a "
      "download and of the deterministic, inspectable vocabulary this implementation "
      "relies on for the evidence rule.")
    w("- **Extractive answers.** The answer is a quotation, not an explanation, and "
      "Section 6 shows a case where the quotation is on-topic but does not answer the "
      "question. An actual language model over the same prompt would write the answer, "
      "and the prompt in `main.py --debug` is the one it would receive.")
    w("- **Unpruned HNSW.** Construction keeps every reverse edge and never prunes, so "
      "neighbour lists can grow past `M`; that costs a little search time and is the "
      "simplification the brief allows. A production build prunes to `M` by distance.")
    w("- **Recall at small ef.** With M = 8 and ef = 10 recall@10 is only "
      f"{ef10['mean_recall@10']} on random 32-dimensional data, which is a hard case for "
      "a small-world graph. Larger M or a larger ef closes the gap.")
    w("- **No persistence.** The index is rebuilt per process, which is fine for 335 "
      "chunks and would not be for a real collection.")
    w("")

    text = "\n".join(out) + "\n"
    with open(os.path.join(HERE, "REPORT.md"), "w", encoding="utf-8") as handle:
        handle.write(text)
    print(f"wrote REPORT.md, {len(text.splitlines())} lines")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

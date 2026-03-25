# Vector Databases — A Primer

## What Is a Vector Database?

A vector database is a specialised data store designed to hold high-dimensional numerical vectors
and answer approximate nearest-neighbour (ANN) queries over them with very low latency.
Unlike relational databases that operate on exact string or numeric matches, vector databases
compare data by geometric proximity in embedding space.

## How Are Vectors Created?

Machine-learning models called *embedding models* transform raw data — text, images, audio, or
structured records — into dense float arrays. Similar items cluster together; dissimilar items
are far apart. Common embedding models include:

- **Sentence-BERT** (sentence-transformers library) — 384–1 024 dimensions, optimised for
  semantic text similarity.
- **OpenAI text-embedding-3-small** — 1 536 dimensions, general-purpose, accessible via API.
- **CLIP** — joint text-image embeddings used for multimodal search.

## Approximate Nearest Neighbour (ANN) Algorithms

Performing an exact brute-force search over millions of vectors is too slow for interactive
applications. ANN algorithms trade a small amount of recall for dramatic speed gains:

- **HNSW (Hierarchical Navigable Small World)** — graph-based, excellent recall/speed balance.
- **IVF (Inverted File Index)** — clusters vectors into Voronoi cells; probes only nearby cells.
- **PQ (Product Quantisation)** — compresses vectors to reduce memory and accelerate computation.

## Endee Vector Database

Endee is an open-source, high-performance vector database implemented in C++ with SIMD
acceleration (AVX2, AVX512, NEON, SVE2). Key differentiators:

- Handles up to **1 billion vectors on a single node** without distributed overhead.
- Uses **INT8 quantisation** by default to cut memory usage while preserving recall.
- Supports **cosine**, **dot-product**, and **Euclidean** distance metrics.
- Ships a REST API and SDKs for Python, TypeScript, Java, and Go.
- Deployable via Docker Compose in under five minutes.

## Use Cases

| Use Case | Description |
|---|---|
| Semantic Search | Find documents by meaning, not just keywords. |
| RAG (Retrieval-Augmented Generation) | Ground LLM responses in retrieved facts. |
| Recommendations | Surface similar products, articles, or songs. |
| Duplicate Detection | Cluster near-duplicate records for deduplication. |
| Anomaly Detection | Flag vectors far from all known clusters. |
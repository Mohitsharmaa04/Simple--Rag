# VectorDB — High-Performance Vector Database in C++ from Scratch

A thread-safe, low-latency **Vector Database** implemented from the ground up in C++17 with a modern web UI. The engine implements three spatial search structures side-by-side: **Hierarchical Navigable Small World (HNSW)** graphs, **K-Dimensional Trees (KD-Trees)**, and **Brute Force (Flat)** search. It includes a **Retrieval-Augmented Generation (RAG) pipeline** powered by a local LLM via Ollama.

This project demonstrates the core data structures, graph-traversal mechanics, and mathematical search strategies used by production-grade vector databases like Pinecone, Milvus, and Chroma.

---

## 🖥️ System Architecture Overview

```
                          ┌──────────────────────────┐
                          │    Client Web UI / API   │
                          └─────────────┬────────────┘
                                        │ (HTTP REST / JSON)
                                        ▼
                          ┌──────────────────────────┐
                          │    cpp-httplib Server    │
                          └─────────────┬────────────┘
                                        │
                 ┌──────────────────────┴──────────────────────┐
                 ▼                                             ▼
     ┌───────────────────────┐                     ┌───────────────────────┐
     │  VectorDB (16-Dim)    │                     │  DocumentDB (768-Dim) │
     │  - Thread-Safe (Mutex)│                     │  - Thread-Safe (Mutex)│
     │  - Demo Categorical   │                     │  - Dynamic Dimension  │
     └───────────┬───────────┘                     └───────────┬───────────┘
                 │                                             │
      ┌──────────┼──────────┐                                  │
      ▼          ▼          ▼                                  ▼
┌──────────┐┌──────────┐┌──────────┐                     ┌──────────┐
│  HNSW    ││ KD-Tree  ││  Flat    │                     │  HNSW    │
│  Graph   ││  Binary  ││  (Brute) │                     │  Graph   │
└──────────┘└──────────┘└──────────┘                     └──────────┘
                                                               │
                                                               ▼
                                                   ┌───────────────────────┐
                                                   │     Ollama Client     │
                                                   └───────────┬───────────┘
                                                               │ (HTTP / 11434)
                                                               ▼
                                                   ┌───────────────────────┐
                                                   │ Local Ollama Service  │
                                                   │ - nomic-embed-text    │
                                                   │ - llama3.2            │
                                                   └───────────────────────┘
```

The server architecture is decoupled into two primary data stores:
1. **`VectorDB`**: Designed for benchmarking and visual analysis. Hosts 16-dimensional static vectors categorized semantically (CS, Math, Food, Sports), and routes queries in parallel to Brute Force, KD-Tree, and HNSW indexes to evaluate search accuracy and latency profiles.
2. **`DocumentDB`**: A production-analogue index tailored for high-dimensional document chunks. It ingests arbitrary text, tokenizes/chunks it with sliding-window overlaps, generates 768-dimensional embeddings using Ollama's `nomic-embed-text` API, and queries them using a dedicated HNSW index to serve the RAG pipeline.

---

## 🧮 Mathematical Foundations & Algorithmic Design

### 1. Distance Metrics
The core engine computes distances using three vector operations, optimized for standard float arrays:

* **Euclidean ($L_2$) Distance**:
  $$d(\mathbf{u}, \mathbf{v}) = \sqrt{\sum_{i=1}^{D} (u_i - v_i)^2}$$
  *Best for physical coordinate/metric space distances.*

* **Cosine Distance (Angular Similarity)**:
  $$d_c(\mathbf{u}, \mathbf{v}) = 1 - \frac{\mathbf{u} \cdot \mathbf{v}}{\|\mathbf{u}\|_2 \|\mathbf{v}\|_2} = 1 - \frac{\sum u_i v_i}{\sqrt{\sum u_i^2}\sqrt{\sum v_i^2}}$$
  *Normalizes magnitude differences, focusing strictly on direction; optimal for text/document embedding spaces.*

* **Manhattan ($L_1$) Distance**:
  $$d_m(\mathbf{u}, \mathbf{v}) = \sum_{i=1}^{D} |u_i - v_i|$$
  *Computes grid-aligned distance paths.*

---

### 2. Hierarchical Navigable Small World (HNSW)
HNSW builds a multi-layer graph structures where search resembles a skip-list:

```
Layer 2 (Sparsest)   [ep] ──────────────────────────► [Node B]
                                                          │
                                                          ▼
Layer 1 (Sparse)     [Node A] ──────► [Node C] ──────► [Node B] ──────► [Node D]
                        │                                 │
                        ▼                                 ▼
Layer 0 (Dense)      [Node A] ─► [Node E] ─► [Node C] ─► [Node B] ─► [Node F]
```

* **Probabilistic Layer Assignment**:
  Each node is assigned a maximum layer $l$ using a decaying probability distribution:
  $$l = \lfloor -\ln(\text{uniform}(0, 1)) \cdot m_L \rfloor \quad \text{where} \quad m_L = \frac{1}{\ln(M)}$$
  * $M$: Parameter defining the maximum outgoing links per node per layer (default: `16`).
  * $M_0$: Parameter defining the maximum outgoing links for Layer 0 (default: `2 * M = 32`).

* **Search Phase**:
  1. Start search from the global entry point `entryPt` at the highest layer `topLayer`.
  2. Grep local neighbors on the current layer, moving greedily to the neighbor closest to query vector $q$.
  3. When a local minimum is reached, drop down one layer and repeat using the local minimum as the new entry point.
  4. At Layer 0, transition from a greedy search to a beam search. A priority queue of size $ef$ (`ef_search`) tracks candidate nodes to balance recall accuracy and compute cost.

* **Insertion Phase**:
  1. Perform greedy routing from the highest layer down to the node's assigned maximum layer $l$.
  2. From layer $l$ down to 0, run `searchLayer` with beam size $ef\_build$ to identify the closest neighbor candidates.
  3. Form bidirectional edges to the closest $M$ (or $M_0$ at Layer 0) neighbors.
  4. Shrink/prune connection lists if they exceed layer maximums by keeping only the nearest neighbors.

---

### 3. K-Dimensional Tree (KD-Tree)
A KD-Tree is a binary space-partitioning tree that organizes points in $K$-dimensional space:

* **Node Splitting**: The space partition cycles through the dimensions sequentially:
  $$\text{axis} = d \pmod D$$
  Points with coordinates less than the node's value along the current axis go to the left child, and greater coordinates go to the right child.
* **Pruning Logic**: During K-Nearest Neighbors search, the algorithm recursively traverses the tree to find leaf nodes first. On backtrack, it prunes the opposite branch if the boundary of the query hypersphere doesn't cross the splitting hyperplane:
  $$|q_{\text{axis}} - p_{\text{axis}}| \ge d_{\text{max\_heap}}$$
  * **Curse of Dimensionality**: When $D > 20$, the query hypersphere almost always intersects every dividing hyperplane. The pruning criteria fails, causing the KD-Tree search complexity to degrade from $\mathcal{O}(\log N)$ to $\mathcal{O}(N)$ (Brute Force).

---

## 🛠️ Data Ingestion & RAG Pipeline

For text documents, the database implements a complete Retrieval-Augmented Generation workflow:

```
[ Ingestion Pipeline ]
Raw Document  ──► [ Sliding-Window Chunker ] ──► Chunks (250 words, 30 word overlap)
                                                    │
                                                    ▼
Ollama /api/generate ◄── Context Chunks + Query ◄── [ Ollama /api/embeddings (768D) ]
```

1. **Sliding-Window Chunker**:
   Splits long text documents into overlapping segments of size $W_c = 250$ words, with a step size of $S_c = W_c - O_c = 220$ words ($O_c = 30$ overlap words) to ensure semantic continuity across boundary points.
2. **Dense Embeddings**:
   Passes each chunk to Ollama using `nomic-embed-text` to generate a 768-dimensional float vector.
3. **Graph Storage**:
   Inserts the vector into the `DocumentDB` HNSW graph using **Cosine Distance**.
4. **Retrieval & LLM Synthesis**:
   * A user question is embedded to 768D.
   * HNSW retrieves the top-$k$ nearest context document chunks (filtered by maximum Cosine distance threshold).
   * Context is merged into a system template prompt and dispatched to `llama3.2` to synthesize a localized answer without hallucination.

---

## 🔌 REST API Specification

All payloads are exchanged in JSON format. The server runs on `http://localhost:8080`.

### 🧬 Demo Vector Endpoints

#### 1. Insert Vector
* **Endpoint**: `POST /insert`
* **Request Body**:
  ```json
  {
    "metadata": "Custom vector sample",
    "category": "cs",
    "embedding": [0.90, 0.85, 0.72, 0.68, 0.12, 0.08, 0.15, 0.10, 0.05, 0.08, 0.06, 0.09, 0.07, 0.11, 0.08, 0.06]
  }
  ```
* **Response**:
  ```json
  {"status":"inserted","id":21}
  ```

#### 2. K-NN Search
* **Endpoint**: `GET /search`
* **Query Parameters**:
  * `v`: Comma-separated list of float values (e.g., `0.1,0.2,...`) representing the query vector.
  * `k`: Number of nearest neighbors to return (default: `5`).
  * `metric`: `cosine`, `euclidean`, or `manhattan` (default: `cosine`).
  * `algo`: `hnsw`, `kdtree`, or `bruteforce` (default: `hnsw`).
* **Response**:
  ```json
  {
    "query_time_us": 124,
    "algorithm": "hnsw",
    "metric": "cosine",
    "hits": [
      {
        "id": 1,
        "metadata": "Linked List: nodes connected by pointers",
        "category": "cs",
        "distance": 0.0152,
        "embedding": [0.9000, 0.8500, ...]
      }
    ]
  }
  ```

#### 3. Benchmark Comparison
* **Endpoint**: `GET /benchmark`
* **Query Parameters**: Similar to `/search` (requires query vector `v`).
* **Response**: Evaluates search latency of all three structures.
  ```json
  {
    "vector_count": 20,
    "bruteforce_us": 32,
    "kdtree_us": 45,
    "hnsw_us": 18
  }
  ```

#### 4. Graph Inspection (HNSW Info)
* **Endpoint**: `GET /hnsw-info`
* **Response**: Exposes the internals of the layered graph representation.
  ```json
  {
    "node_count": 20,
    "top_layer": 2,
    "nodes_per_layer": [20, 5, 2],
    "edges_per_layer": [34, 6, 1],
    "nodes": [
      {"id": 1, "metadata": "Linked List...", "category": "cs", "max_layer": 1}
    ],
    "edges": [
      {"src": 1, "dst": 2, "layer": 0}
    ]
  }
  ```

---

### 📄 Document & RAG Endpoints

#### 1. Ingest Text Document
* **Endpoint**: `POST /doc/insert`
* **Request Body**:
  ```json
  {
    "title": "Machine Learning Notes",
    "text": "Supervised learning relies on labeled data. Unsupervised learning finds hidden structures..."
  }
  ```
* **Response**:
  ```json
  {"status":"inserted","chunks":1,"dimensions":768}
  ```

#### 2. Query RAG Pipeline
* **Endpoint**: `POST /doc/ask`
* **Request Body**:
  ```json
  {
    "question": "What is the difference between supervised and unsupervised learning?",
    "k": 3
  }
  ```
* **Response**:
  ```json
  {
    "answer": "Supervised learning utilizes labeled datasets to train algorithms for classification or regression tasks, whereas unsupervised learning analyzes unlabeled data to detect patterns and groupings...",
    "context": [
      {
        "id": 4,
        "title": "Machine Learning Notes",
        "text": "Supervised learning relies on labeled data. Unsupervised learning...",
        "distance": 0.1423
      }
    ]
  }
  ```

---

## 🚀 Setup & Installation (Windows / macOS / Linux)

### Compilation Flags
Compile with standard optimization flags to enable compiler auto-vectorization and clean socket linking:

```bash
# macOS / Linux
g++ -std=c++17 -O3 main.cpp -o db -pthread

# Windows (MSYS2 / MinGW-w64)
g++ -std=c++17 -O3 main.cpp -o db.exe -lws2_32
```
* `-O3`: Enables high-level compiler optimizations, loop vectorization, and aggressive inlining.
* `-lws2_32`: Windows socket library dependency for `cpp-httplib` networking.

### Local Ollama Backend setup
1. Install [Ollama](https://ollama.com).
2. Download embedding and generative LLM structures:
   ```bash
   ollama pull nomic-embed-text
   ollama pull llama3.2
   ```
3. Ensure the daemon runs in the background on port `11434`.

---

## 📊 Class Details (C++ Implementation)

* **`HNSW`**: Manages the multi-layered graph structures. Uses standard template library structures (`std::unordered_map` for nodes, `std::vector` for adjacency representations, and `std::priority_queue` for closest neighbor exploration). Thread safety is enforced by the wrapping engine.
* **`KDTree`**: Implements basic recursive space partition. Provides full dynamic index updates via `rebuild()` to reorganize tree balance when nodes are removed.
* **`VectorDB` & `DocumentDB`**: Wrap the underlying indexing structures in a monitor pattern. All operations (read/write/update) are synchronized via `std::lock_guard<std::mutex>` to guarantee thread safety.
* **`OllamaClient`**: Leverages `httplib::Client` to execute HTTP POST calls against the local LLM runtime, handling string escaping, JSON payload composition, and output extraction manually.

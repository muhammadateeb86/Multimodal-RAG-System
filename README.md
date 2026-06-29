# Advanced Information Retrieval Systems

This repository contains the end-to-end implementation of two advanced Information Retrieval (IR) pipelines developed as part of a deep dive into neural search and multimodal intelligence frameworks. 

1. **Multimodal Retrieval-Augmented Generation (RAG)**: A visual-and-textual document parsing, vector indexing, and generative pipeline designed to extract knowledge from unstructured text and complex visual components (diagrams, financial charts, and tables).
2. **Optimized Semantic Product Search & Neural Learning-to-Rank (LTR)**: A scalable, multi-stage search engine optimizing product discovery and precision using the Amazon ESCI (E-Commerce Search Relevance) benchmark dataset.

Both applications feature interactive front-ends (**Gradio** for the Multimodal RAG and **Streamlit** for the Product Search matrix) engineered for immediate deployment and prototyping.

---

## 🛠️ Core System Architectures

### 1. Multimodal Retrieval-Augmented Generation (RAG)
Standard text-based RAG engines drop essential data when encountering visual representations like financial charts, architectural layout schemas, or inline tables. This pipeline explicitly parses, encodes, and maintains semantic references across both text and layout blocks.

* **Document Ingestion & Image OCR:** Reads complex, multi-page PDFs using `PyMuPDF` (`fitz`). Structural pages are partitioned into raw character sequences alongside bounding-box extractions of diagrams and images processed via `Tesseract OCR` to ensure text within graphics is fully captured.
* **Dual-Aspect Embeddings:** Text fragments are tokenized and vectorized using dense representations via `Sentence-BERT` (or customized transformer variants), while raw and cropped visual structures are projected into an aligned, shared vision-language space via a pre-trained `CLIP` (Contrastive Language-Image Pre-training) model architecture.
* **Hybrid Context Vector Store:** Employs an optimized `FAISS` index containing multi-index projections. Searches map query vectors against text coordinates and visual embeddings concurrently to return highly relevant context wrappers.
* **Generation Engine:** Integrates open-ended Large Language Models powered by structured context prompts. Prompts utilize **Chain-of-Thought (CoT)** sequencing and structured **Few-Shot learning** patterns to force strict alignment with historical visual contexts, mitigating downstream model hallucination.

### 2. E-Commerce Semantic Search & Neural Learning-to-Rank (LTR)
Traditional search indices rely on lexical keyword string matching (such as BM25), which often fails to capture user intent due to vocabulary mismatches or abstract syntax. This module addresses this limitation via a dual-stage neural retrieval and ranking architecture.

* **Bi-Encoder Pre-retrieval:** Fine-tunes a `Sentence-Transformers` framework (`Sentence-BERT`) on the query-to-product mapping matrices provided by the large-scale Amazon ESCI dataset to bridge structural syntax gaps.
* **Sub-linear Inverted Indexing:** Vectorized product descriptions, attributes, and catalogs are mapped inside flat `FAISS` indices, enabling sub-millisecond similarity lookups across massive catalogs during runtime execution.
* **Neural Re-ranking (RankMLP):** Candidate sets retrieved during primary semantic search are compiled and evaluated through a highly optimized Deep Multi-Layer Perceptron (MLP). Feature engineering combines dense vector abstractions, directional margins ($u - v$), and element-wise cross-interaction patterns ($u \odot v$) to predict non-linear relevance classifications.
* **Multi-Stage Processing:** Hybrid lookups combine structural matches with localized neural vector representations, flowing directly into the RankMLP layer to deliver precise, contextual product results.

---

## 📁 Repository Structure

```text
├── MultiRag.ipynb          # Jupyter notebook mapping the Multimodal RAG engine
├── SemanticProdSearch.py   # Codebase for the Amazon ESCI Search & RankMLP matrix
├── README.md               # Repository documentation and run definitions
└── requirements.txt        # System application dependency file

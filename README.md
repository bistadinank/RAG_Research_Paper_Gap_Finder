# RAG Basics — From PDF to Research Gap Finder

This repository walks through building a **Retrieval-Augmented Generation (RAG)** system from scratch, starting with the simplest possible step (reading a PDF) and ending with a tool that actively finds research gaps across a set of academic papers.

Each file is a standalone learning step. You can read them in order to understand how every piece works before the next one builds on it.

---

## How is this different from just giving ChatGPT 20 PDFs?

For casual use with a handful of papers — it is not that different. But here is where the distinction matters:

| | ChatGPT + PDFs | This RAG system |
|---|---|---|
| Scale | Hits limits around 5-10 long papers (context window fills up) | Handles hundreds of papers — retrieval filters before the LLM ever sees text |
| What the LLM reads | The entire PDF every time | Only the 15-20 most relevant chunks per question (~3-4K tokens) |
| Cost | Expensive — you pay for every token of every PDF on every question | Free — Ollama runs locally, no API key needed |
| Privacy | Your papers go to OpenAI's servers | Everything stays on your machine |
| Section filtering | Cannot say "only look in limitations sections" | Can filter by section, paper, or any metadata |
| Transparency | Black box — you cannot see what it is reading | You see exactly which chunks went into the prompt |
| Reproducibility | Different answer each time | Same retrieval logic produces consistent, auditable results |

**Where ChatGPT genuinely wins:** for 3-5 papers and casual questions, just use ChatGPT. It is faster to set up and the model quality is higher out of the box.

**Where this system wins:** when you have more papers than fit in a context window, need to run many queries without paying per token, need to filter by section or paper programmatically, want the pipeline as part of a larger application, or your papers are sensitive and cannot leave your machine.

The honest framing: what we built is the foundation of how production systems like Perplexity, NotebookLM, and enterprise search tools work under the hood. ChatGPT with PDFs is a convenience wrapper around a similar idea — but without the control, scale, or transparency.

---

## Why RAG?

Large language models like GPT or Llama are trained on general internet data up to a cutoff date. If you ask them about a specific research paper, a private document, or a niche topic, they will either not know it or hallucinate — confidently making things up.

RAG solves this by giving the model the right text to read at query time:

```
Without RAG:  "What does paper X say?" → LLM guesses from memory → hallucination risk
With RAG:     "What does paper X say?" → retrieve relevant chunks → LLM reads them → grounded answer
```

The model is not remembering — it is reading. This is the core idea behind every step in this repository.

---

## The Pipeline

```
PDF files
   ↓
01_load_pdf.py       Extract raw text from a PDF
   ↓
02_chunk.py          Split text into overlapping chunks
   ↓
03_embed.py          Convert each chunk into a vector (list of numbers representing meaning)
   ↓
04_store.py          Store chunks + vectors in ChromaDB (a vector database)
   ↓
05_rag.py            Embed a question → search ChromaDB → pass top chunks to an LLM → answer
   ↓
06_multi_store.py    Scale up: load many PDFs, detect sections, store with metadata
   ↓
07_gap_finder.py     Use section metadata to find research gaps across all papers
```

---

## File by File

### `utils.py`
Helper functions shared across files: `load_pdf()` reads a PDF into a string, `chunk_text()` splits it into overlapping segments.

### `01_load_pdf.py` — Reading a PDF
The starting point. A PDF is not plain text — it is a binary format with embedded fonts, layout, and images. `pypdf` extracts the readable text from each page and joins it together.

**Why this step matters:** everything downstream depends on the quality of text extraction. If the PDF has scanned images instead of real text, extraction will fail or produce garbled output.

### `02_chunk.py` — Splitting into Chunks
A full research paper is too long to fit in a model's context window or to search meaningfully. We split it into overlapping segments (e.g. 500 characters with 100-character overlap).

**Why overlap?** A sentence that falls at the boundary between two chunks would be cut in half. Overlap ensures every sentence appears fully in at least one chunk.

**Why this step matters:** chunk size directly affects retrieval quality. Too large and retrieved chunks contain irrelevant content. Too small and they lose context.

### `03_embed.py` — Turning Text into Numbers
Computers cannot understand meaning — they understand numbers. An embedding model (`all-MiniLM-L6-v2`) converts each chunk into a list of 384 numbers where similar meanings produce similar numbers.

```
"the dog chased the cat"     → [0.21, -0.54, 0.87, ...]
"the dog ran after the cat"  → [0.22, -0.53, 0.86, ...]  ← very close
"machine learning is great"  → [-0.91, 0.12, -0.33, ...] ← very different
```

This is what enables meaning-based search rather than keyword matching.

**Why this step matters:** the embedding model is the foundation of all retrieval. Every query and every chunk must be embedded with the same model — mixing models breaks similarity search because the number spaces do not align.

### `04_store.py` — Storing in a Vector Database
ChromaDB stores three things together for each chunk: the original text, its embedding vector, and a unique ID. At query time, it compares a question's embedding against all stored vectors using cosine similarity and returns the closest matches.

**Why not just use a regular database?** A regular database searches by exact values. ChromaDB searches by meaning — it finds chunks that are semantically close to the question even if no words match exactly.

### `05_rag.py` — The Full RAG Loop
This is where retrieval and generation come together:

1. Embed the user's question
2. Search ChromaDB for the most relevant chunks
3. Paste those chunks into a prompt as context
4. Ask a local LLM (Llama via Ollama) to answer using only that context

The LLM is not remembering the paper — it is reading the retrieved chunks in real time. This grounds the answer in actual text and reduces hallucination.

**Why Ollama?** Ollama runs open-source models like Llama entirely on your machine. No API key, no cost, no internet required after the one-time model download.

### `06_multi_store.py` — Scaling to Many Papers with Metadata
`04_store.py` handled one paper with no identity attached to chunks. This file handles a whole folder of PDFs and attaches metadata to every chunk:

```python
{"paper": "chen_et_al", "section": "limitations"}
```

**Section-aware chunking:** instead of splitting blindly every 500 characters, the file first detects known research paper section headers (Introduction, Related Work, Methods, Results, Discussion, Limitations, Conclusion, etc.) and splits there. This keeps related content together.

**Why metadata matters:** with section labels stored alongside each chunk, you can later filter searches — for example, retrieve only from `limitations` sections across all papers. Without metadata, every chunk is anonymous and you cannot do targeted retrieval.

**Why section detection and not just numbering?** Section headers in papers are meaningful — `limitations` signals unsolved problems, `future work` signals open directions. A number like `3.` means nothing on its own. The system anchors on known section names regardless of whether they appear as `"3. Methodology"`, `"III. Methods"`, or just `"METHODS"`.

### `07_gap_finder.py` — Finding Research Gaps
This is the application everything was building toward. A research gap is something the field has not solved yet. Authors signal gaps in predictable places: limitations, future work, discussion, and conclusion sections.

The gap finder does two retrievals:

1. **Targeted:** search only within gap-signal sections (limitations, discussion, conclusion) filtered by ChromaDB's `where` clause
2. **Broad:** search across all sections for semantic similarity to the research topic

Both sets of chunks are combined, labelled with paper name and section, and passed to Llama with a prompt specifically designed to surface what is missing rather than what is known.

**Why two retrievals?** The targeted search finds explicit admissions of limitations. The broad search catches relevant context from methods or introduction sections that helps the model understand what approaches have been tried. Together they give the LLM a fuller picture.

**The difference from basic RAG:**

| Basic RAG (`05_rag.py`) | Gap Finder (`07_gap_finder.py`) |
|---|---|
| "What do these papers say about X?" | "What do these papers fail to address about X?" |
| Single semantic search | Targeted section search + broad search |
| No metadata filtering | Filters by section (limitations, discussion, etc.) |
| One paper | Many papers |
| Answer from context | Gaps, contradictions, and blind spots |

---

## Setup

**Requirements:** Python 3.9+, [Ollama](https://ollama.com)

```bash
# 1. Clone the repo
git clone <your-repo-url>
cd RAG-basics-learning

# 2. Create a virtual environment
python -m venv venv
source venv/bin/activate      # Mac/Linux
venv\Scripts\activate         # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Install and start Ollama
brew install ollama            # Mac
ollama pull llama3.2
brew services start ollama

# 5. Add your PDFs
mkdir papers
# drop your PDF files into the papers/ folder

# 6. Run the pipeline
python 06_multi_store.py      # index all papers
python 07_gap_finder.py       # find research gaps
```

To change the research topic being analysed, edit the `TOPIC` variable in `07_gap_finder.py`.

---

## How Cosine Similarity Works

When you search ChromaDB, it computes cosine similarity between your question vector and every stored chunk vector:

```
cosine(A, B) = dot(A, B) / (|A| × |B|)
```

This measures the angle between two vectors — 1.0 means identical direction (same meaning), 0.0 means perpendicular (unrelated). Length of the vector does not matter, only direction. This is why it works even when a chunk uses different words than the question — if the meaning points in the same direction, the similarity score is high.

---

## Limitations of This System

- **Section detection is best-effort.** PDFs do not encode semantic structure — text is extracted as a flat stream. Some papers have unusual formatting and fall back to a single `body` section with no section labels.
- **Small local model.** Llama 3.2 is capable but smaller than commercial models. Gap analysis quality improves significantly with a larger model.
- **Copyrighted papers.** The `papers/` folder is excluded from this repository. You must supply your own PDFs.
- **Re-indexing required.** Adding new papers requires re-running `06_multi_store.py` to rebuild the collection from scratch.

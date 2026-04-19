import chromadb
import pypdf
import re
from pathlib import Path
from sentence_transformers import SentenceTransformer

# HOW THIS IS DIFFERENT FROM 04_store.py:
#
# 04_store.py stored chunks with no identity — just chunk_0, chunk_1, ...
# You couldn't tell which paper a chunk came from.
#
# This file stores chunks with METADATA:
#   - which paper (filename)
#   - which section (Introduction, Methods, Conclusion, etc.)
#
# ChromaDB lets you attach a dict to every chunk.
# That dict travels with the chunk and can be used to filter searches later.
#
# SECTION-AWARE CHUNKING:
# Instead of blindly splitting every 500 characters, we first try to detect
# section headers (like "3. Methodology" or "CONCLUSION").
# This keeps related content together and — crucially for gap-finding —
# lets us query specifically from Future Work / Limitations sections.

# --------------------------------------------------------------------------
# Common section header patterns in research papers
# --------------------------------------------------------------------------
# Known research paper section names — with or without a number/roman numeral prefix.
# Examples that all match the same section "introduction":
#   "Introduction", "1 INTRODUCTION", "1. Introduction", "I. Introduction"
# We anchor on the KNOWN WORD, not on the numbering.
KNOWN_SECTIONS = [
    "Abstract",
    "Introduction",
    "Related Work", "Literature Review",
    "Background",
    "Methodology", "Method", "Methods", "Approach",
    "Experiment", "Experiments", "Experimental Setup", "Experimental Results",
    "Evaluation",
    "Results", "Results and Discussion",
    "Discussion",
    "Conclusion", "Conclusions",
    "Future Work",
    "Limitation", "Limitations",
    "References",
    "Acknowledgement", "Acknowledgements", "Acknowledgment", "Acknowledgments",
    "Findings",
]

# Build a pattern that matches any known section name,
# optionally preceded by a number/roman numeral prefix.
_section_words = "|".join(re.escape(s) for s in KNOWN_SECTIONS)
SECTION_PATTERNS = re.compile(
    r'^\s*'                              # start of line, optional whitespace
    r'(?:\d{1,2}\.?\s+)?'               # optional: "1 " or "1. " prefix
    r'(?:[IVXLC]{1,5}\.?\s+)?'          # optional: "IV. " roman numeral prefix
    r'(' + _section_words + r')'        # the actual known section name
    r'\s*$',                            # end of line
    re.IGNORECASE | re.MULTILINE
)

def extract_sections(text):
    """
    Split paper text into (section_name, section_text) pairs.
    Falls back to a single "body" section if no headers are detected.
    """
    matches = list(SECTION_PATTERNS.finditer(text))

    if not matches:
        return [("body", text)]

    sections = []
    for i, match in enumerate(matches):
        section_name = match.group(1).strip().lower()
        start = match.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        section_text = text[start:end].strip()
        if section_text:
            sections.append((section_name, section_text))

    return sections


def chunk_section(text, chunk_size=600, overlap=100):
    """Split a section into overlapping chunks."""
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end].strip())
        start += chunk_size - overlap
    # skip tiny chunks and ensure everything is a plain string
    return [c for c in chunks if isinstance(c, str) and len(c) > 50]


def load_pdf_text(path):
    reader = pypdf.PdfReader(path)
    text = ""
    for page in reader.pages:
        t = page.extract_text()
        if t:
            text += t
    return text


# --------------------------------------------------------------------------
# Setup
# --------------------------------------------------------------------------
PAPERS_DIR = Path("./papers")
pdf_files = list(PAPERS_DIR.glob("*.pdf"))

if not pdf_files:
    print("No PDFs found in ./papers/ — add your papers there and re-run.")
    exit()

print(f"Found {len(pdf_files)} paper(s): {[p.name for p in pdf_files]}\n")

# Wipe and recreate the collection on every run so we start clean
client = chromadb.PersistentClient(path="./chroma_db")
if "research_gaps" in [c.name for c in client.list_collections()]:
    client.delete_collection("research_gaps")
collection = client.create_collection(name="research_gaps")

embed_model = SentenceTransformer("all-MiniLM-L6-v2")

# --------------------------------------------------------------------------
# Process each paper
# --------------------------------------------------------------------------
total_chunks = 0

for pdf_path in pdf_files:
    paper_name = pdf_path.stem  # filename without .pdf extension
    print(f"Processing: {pdf_path.name}")

    text = load_pdf_text(pdf_path)
    sections = extract_sections(text)

    print(f"  Detected {len(sections)} section(s): {[s[0] for s in sections]}")

    paper_chunks = []
    paper_meta = []
    paper_ids = []

    for section_name, section_text in sections:
        chunks = chunk_section(section_text)
        for i, chunk in enumerate(chunks):
            paper_chunks.append(chunk)
            paper_meta.append({
                "paper": paper_name,
                "section": section_name,
            })
            # ID format: papername__section__i (unique across all papers)
            chunk_id = f"{paper_name}__{section_name}__{total_chunks + i}"
            paper_ids.append(chunk_id)

        total_chunks += len(chunks)

    # Embed and store all chunks from this paper
    print(f"  Embedding {len(paper_chunks)} chunks...")
    embeddings = embed_model.encode(paper_chunks, show_progress_bar=False).tolist()

    # ChromaDB has a max batch size of 5000 — split if needed
    batch_size = 500
    for i in range(0, len(paper_chunks), batch_size):
        collection.add(
            documents=paper_chunks[i:i+batch_size],
            embeddings=embeddings[i:i+batch_size],
            metadatas=paper_meta[i:i+batch_size],
            ids=paper_ids[i:i+batch_size],
        )

    print(f"  Stored {len(paper_chunks)} chunks with paper + section metadata.\n")

print(f"Done. Collection 'research_gaps' now has {collection.count()} total chunks.")
print(f"Papers stored: {list(set(p.stem for p in pdf_files))}")

# --------------------------------------------------------------------------
# Quick sanity check — show what sections were found across all papers
# --------------------------------------------------------------------------
print("\n--- METADATA SAMPLE (first 5 chunks) ---")
sample = collection.get(limit=5, include=["metadatas", "documents"])
for meta, doc in zip(sample["metadatas"], sample["documents"]):
    print(f"  [{meta['paper']}] [{meta['section']}] → {doc[:80]}...")

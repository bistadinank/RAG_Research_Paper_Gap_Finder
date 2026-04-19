import chromadb
from openai import OpenAI
from sentence_transformers import SentenceTransformer

# HOW GAP FINDING WORKS:
#
# A research gap is something the field hasn't solved yet.
# Authors signal gaps in three places:
#   - "limitations" sections  → problems with their own work
#   - "future work" sections  → problems they couldn't solve
#   - "conclusion" sections   → what's left to do
#   - "discussion" sections   → tensions and open questions
#
# Strategy:
#   1. Retrieve chunks specifically from those high-signal sections
#   2. Also retrieve chunks semantically similar to a research topic
#   3. Combine both into one context
#   4. Ask the LLM: what's missing, unsolved, or contradicted?

# --------------------------------------------------------------------------
# Connect to the collection built in 06_multi_store.py
# --------------------------------------------------------------------------
db = chromadb.PersistentClient(path="./chroma_db")
collection = db.get_collection("research_gaps")
embed_model = SentenceTransformer("all-MiniLM-L6-v2")
llm = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")

print(f"Loaded collection with {collection.count()} chunks.\n")

# --------------------------------------------------------------------------
# Ask the user for a research topic interactively
# --------------------------------------------------------------------------
print("What research topic do you want to find gaps in?")
print("Example: 'interactive machine learning annotation with user clicks'")
print("Example: 'human-centred AI design with non-expert users'")
TOPIC = input("\nEnter topic: ").strip()

if not TOPIC:
    print("No topic entered — exiting.")
    exit()

print(f"\nFinding gaps related to: '{TOPIC}'\n")

# --------------------------------------------------------------------------
# Step 1: Retrieve from high-signal sections (limitations, future work, etc.)
# These sections are where authors admit what's unsolved.
# We use ChromaDB's 'where' filter to only search within these sections.
# --------------------------------------------------------------------------
GAP_SECTIONS = ["limitations", "future work", "conclusion", "conclusions",
                 "discussion", "results and discussion"]

topic_embedding = embed_model.encode([TOPIC]).tolist()

gap_chunks = []

for section in GAP_SECTIONS:
    try:
        results = collection.query(
            query_embeddings=topic_embedding,
            n_results=3,
            where={"section": section},
            include=["documents", "metadatas"]
        )
        for doc, meta in zip(results["documents"][0], results["metadatas"][0]):
            gap_chunks.append({
                "text": doc,
                "paper": meta["paper"],
                "section": meta["section"]
            })
    except Exception:
        # section might not exist in any paper — skip silently
        pass

# --------------------------------------------------------------------------
# Step 2: Broad semantic search across ALL sections
# Catches relevant content even if it's not in a gap-specific section.
# --------------------------------------------------------------------------
broad_results = collection.query(
    query_embeddings=topic_embedding,
    n_results=10,
    include=["documents", "metadatas"]
)

broad_chunks = []
for doc, meta in zip(broad_results["documents"][0], broad_results["metadatas"][0]):
    broad_chunks.append({
        "text": doc,
        "paper": meta["paper"],
        "section": meta["section"]
    })

# --------------------------------------------------------------------------
# Step 3: Combine and deduplicate
# --------------------------------------------------------------------------
seen = set()
all_chunks = []
for chunk in gap_chunks + broad_chunks:
    key = chunk["text"][:100]  # use first 100 chars as a dedup key
    if key not in seen:
        seen.add(key)
        all_chunks.append(chunk)

print(f"Retrieved {len(all_chunks)} unique chunks ({len(gap_chunks)} from gap sections, {len(broad_chunks)} from broad search).\n")

# Show what we retrieved so you can verify the right content is going in
print("=" * 60)
print("RETRIEVED CHUNKS (what the LLM will read):")
print("=" * 60)
for i, chunk in enumerate(all_chunks):
    print(f"\n[{i+1}] {chunk['paper']} | {chunk['section'].upper()}")
    print(f"     {chunk['text'][:200].strip()}...")
print("=" * 60 + "\n")

# --------------------------------------------------------------------------
# Step 4: Format context for the LLM
# Each chunk is labelled with its paper and section so the LLM can cite them.
# --------------------------------------------------------------------------
context_parts = []
for i, chunk in enumerate(all_chunks):
    context_parts.append(
        f"[{i+1}] FROM: {chunk['paper']} | SECTION: {chunk['section']}\n{chunk['text']}"
    )

context = "\n\n---\n\n".join(context_parts)

# --------------------------------------------------------------------------
# Step 5: Gap-finding prompt
# This is different from a regular RAG prompt.
# We're not asking "what does the literature say about X?"
# We're asking "what does the literature FAIL to address about X?"
# --------------------------------------------------------------------------
prompt = f"""You are a research analyst helping identify gaps in the literature.

Below are excerpts from multiple research papers related to: "{TOPIC}"

Each excerpt is labelled with the paper name and section it came from.

EXCERPTS:
{context}

Based on these excerpts, identify the key RESEARCH GAPS — problems that are:
- Explicitly admitted as limitations by the authors
- Mentioned as future work
- Contradicted or approached differently across papers
- Assumed but never questioned across all papers

Format your response as a numbered list of 3-6 gaps. For each gap write:
- One sentence describing the gap
- "Signalled by:" followed by the FULL paper name (not just the number) and section,
  exactly as written in the FROM: field of the excerpt
- One short quote or paraphrase from that excerpt as evidence

Be specific. Use the exact paper names from the FROM: labels."""

# --------------------------------------------------------------------------
# Step 6: Ask the LLM
# --------------------------------------------------------------------------
print("Asking Llama to identify research gaps...\n")
print("=" * 60)

response = llm.chat.completions.create(
    model="llama3.2",
    messages=[{"role": "user", "content": prompt}]
)

print(response.choices[0].message.content)
print("=" * 60)

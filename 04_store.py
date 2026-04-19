import chromadb
from sentence_transformers import SentenceTransformer
from utils import load_pdf, chunk_text

# ChromaDB works with 3 concepts:
# 1. Client   — the database itself (stored on disk)
# 2. Collection — like a table, holds your embeddings + the original text
# 3. Add/Query  — insert chunks, then search by meaning

# Create a client that saves to disk (so we don't re-embed every time)
client = chromadb.PersistentClient(path="./chroma_db")

# Create a collection (or load it if it already exists)
collection = client.get_or_create_collection(name="research_papers")

# --- Load and chunk the paper ---
model = SentenceTransformer("all-MiniLM-L6-v2")
text = load_pdf("paper1.pdf")
chunks = chunk_text(text, chunk_size=500, overlap=100)

print(f"Embedding and storing {len(chunks)} chunks...")

# Embed all chunks
embeddings = model.encode(chunks).tolist()

# Store in ChromaDB — needs 3 things:
# - documents: the original text of each chunk (so we can read it back)
# - embeddings: the number lists we just made
# - ids: a unique ID for each chunk
collection.add(
    documents=chunks,
    embeddings=embeddings,
    ids=[f"chunk_{i}" for i in range(len(chunks))]
)

print(f"Stored! Collection now has {collection.count()} chunks.\n")

# --- Now let's actually search it ---
query = "How does the model use user clicks during training?"

print(f"Query: {query}")
print("Searching for the 3 most relevant chunks...\n")

query_embedding = model.encode([query]).tolist()

results = collection.query(
    query_embeddings=query_embedding,
    n_results=3
)

for i, doc in enumerate(results["documents"][0]):
    print(f"--- Result {i+1} ---")
    print(doc[:300])
    print()

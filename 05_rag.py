import chromadb
from openai import OpenAI
from sentence_transformers import SentenceTransformer

# THIS IS THE FULL RAG PIPELINE:
#
#   User question
#       ↓
#   Embed the question  (same model we used to embed the paper)
#       ↓
#   Search ChromaDB     (find the most relevant chunks by meaning)
#       ↓
#   Build a prompt      (question + retrieved chunks as "context")
#       ↓
#   Ask Claude          (LLM reads the context and writes an answer)
#       ↓
#   Answer
#
# Without retrieval, Claude would have to answer from its training data alone.
# With retrieval, Claude reads the actual paper — it can cite specific details
# and won't hallucinate things that aren't there.

# --------------------------------------------------------------------------
# 1. Connect to the database we built in 04_store.py
# --------------------------------------------------------------------------
client_db = chromadb.PersistentClient(path="./chroma_db")
collection = client_db.get_or_create_collection(name="research_papers")

print(f"Loaded collection with {collection.count()} stored chunks.\n")

# --------------------------------------------------------------------------
# 2. Embed the user's question
#    We MUST use the same model that embedded the paper chunks.
#    Mixing models breaks similarity search — the number spaces don't match.
# --------------------------------------------------------------------------
embed_model = SentenceTransformer("all-MiniLM-L6-v2")

question = "How does the model use user clicks during training?"
print(f"Question: {question}\n")

question_embedding = embed_model.encode([question]).tolist()

# --------------------------------------------------------------------------
# 3. Retrieve the top-k most relevant chunks from ChromaDB
#    ChromaDB compares the question embedding to every stored chunk embedding
#    and returns the closest matches (by cosine similarity).
#    n_results=5 gives Claude enough context without overloading the prompt.
# --------------------------------------------------------------------------
results = collection.query(
    query_embeddings=question_embedding,
    n_results=5
)

retrieved_chunks = results["documents"][0]  # list of text strings

print(f"Retrieved {len(retrieved_chunks)} relevant chunks from the paper.\n")

# --------------------------------------------------------------------------
# 4. Build the context block
#    We paste the retrieved chunks into the prompt so Claude can read them.
#    This is "grounding" — Claude must answer FROM this text, not from memory.
# --------------------------------------------------------------------------
context = "\n\n---\n\n".join(retrieved_chunks)

prompt = f"""You are a research assistant. Answer the question below using ONLY
the provided context from the paper. If the context doesn't contain enough
information to answer fully, say so.

CONTEXT FROM THE PAPER:
{context}

QUESTION:
{question}

ANSWER:"""

# --------------------------------------------------------------------------
# 5. Ask Llama (running locally via Ollama — completely free)
#    Ollama exposes an OpenAI-compatible API at localhost:11434.
#    The model runs on YOUR machine — no API key, no internet, no cost.
#    The retrieval step already did the hard work; the LLM just synthesizes.
# --------------------------------------------------------------------------
ollama = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")

print("Sending to Llama (local)...\n")
print("=" * 60)

response = ollama.chat.completions.create(
    model="llama3.2",
    messages=[{"role": "user", "content": prompt}]
)

print(response.choices[0].message.content)
print("=" * 60)

# --------------------------------------------------------------------------
# WHAT JUST HAPPENED (the full RAG loop):
#
#  "user clicks during training?"
#      ↓  embed_model.encode()
#  [0.21, -0.43, ...]   ← question as a vector
#      ↓  collection.query()
#  top-5 chunks about click sampling, correction clicks, epoch resets ...
#      ↓  build prompt
#  "Answer using ONLY this context: <chunks> \n\n QUESTION: ..."
#      ↓  claude.messages.stream()
#  A grounded answer that cites specific mechanisms from the paper
#
# This is RAG: Retrieval-Augmented Generation.
# Retrieval  = ChromaDB finds relevant chunks
# Augmented  = those chunks are injected into the prompt
# Generation = Llama (or any LLM) writes the final answer
#
# The LLM is completely swappable — the retrieval logic stays the same.
# Swap back to Claude by replacing the OpenAI client with anthropic.Anthropic().
# --------------------------------------------------------------------------

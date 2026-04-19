from sentence_transformers import SentenceTransformer
from utils import load_pdf, chunk_text

# WHAT IS AN EMBEDDING?
# A sentence like "the dog chased the cat" means something.
# A computer can't understand meaning — it only understands numbers.
# An embedding is a list of numbers (e.g. 384 numbers) that represents meaning.
#
# The magic: sentences with SIMILAR meaning get SIMILAR numbers.
# "the dog ran after the cat"  -> [0.21, -0.54, 0.87, ...]
# "the dog chased the cat"     -> [0.22, -0.53, 0.86, ...]  <- very close!
# "machine learning is great"  -> [-0.91, 0.12, -0.33, ...] <- very different
#
# This lets us do MEANING-based search, not just keyword matching.
# That's the entire foundation of RAG.

# Load the model — this downloads ~90MB once, then caches locally
model = SentenceTransformer("all-MiniLM-L6-v2")

# --- First, let's see embeddings on simple sentences so the concept is clear ---
print("=== UNDERSTANDING EMBEDDINGS ===\n")

sentences = [
    "The model uses clicks to segment objects",
    "User clicks are used as input for segmentation",
    "The weather in Paris is nice today",
]

embeddings = model.encode(sentences)

for i, (s, e) in enumerate(zip(sentences, embeddings)):
    print(f"Sentence: {s}")
    print(f"Embedding (first 8 numbers): {e[:8].tolist()}")
    print()

# SIMILARITY: how close are two embeddings?
# We use dot product — the higher the number, the more similar
import numpy as np

def similarity(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

print("=== SIMILARITY SCORES ===")
print(f"Sentence 1 vs 2 (should be HIGH): {similarity(embeddings[0], embeddings[1]):.3f}")
print(f"Sentence 1 vs 3 (should be LOW):  {similarity(embeddings[0], embeddings[2]):.3f}")

# --- Now embed our actual paper chunks ---
print("\n=== EMBEDDING PAPER CHUNKS ===\n")

text = load_pdf("paper1.pdf")
chunks = chunk_text(text, chunk_size=500, overlap=100)

print(f"Embedding {len(chunks)} chunks... (may take ~10 seconds)")
chunk_embeddings = model.encode(chunks, show_progress_bar=True)

print(f"\nDone!")
print(f"Each chunk → {len(chunk_embeddings[0])} numbers")
print(f"Shape of all embeddings: {chunk_embeddings.shape}  (chunks x numbers)")

# WHY CHUNK?
# We have 5,733 words. We can't search "which 200 words answer this question?"
# on raw text. So we break it into small overlapping pieces first.
# Later, we'll turn each chunk into an embedding and search by meaning.

from utils import load_pdf, chunk_text

# --- Run it ---
text = load_pdf("paper1.pdf")
chunks = chunk_text(text, chunk_size=500, overlap=100)

print(f"Total characters: {len(text)}")
print(f"Total chunks: {len(chunks)}")
print(f"\n--- Chunk 1 ---")
print(chunks[0])
print(f"\n--- Chunk 2 ---")
print(chunks[1])
print(f"\n--- Last 50 characters of chunk 1 vs first 50 of chunk 2 (the overlap) ---")
print("End of chunk 1:", repr(chunks[0][-100:]))
print("Start of chunk 2:", repr(chunks[1][:100]))

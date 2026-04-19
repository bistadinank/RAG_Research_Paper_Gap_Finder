import pypdf

# A PDF is not plain text. It's a binary format with pages, fonts, layout info.
# pypdf reads that binary format and pulls out just the text for us.

def load_pdf_with_preview(filepath):
    reader = pypdf.PdfReader(filepath)
    print(f"Total pages: {len(reader.pages)}")
    full_text = ""
    for i, page in enumerate(reader.pages):
        text = page.extract_text()
        if text:
            full_text += text
            print(f"\n--- Page {i+1} preview ---")
            print(text[:200])
    return full_text


# --- Run it ---
pdf_path = "paper1.pdf"

text = load_pdf_with_preview(pdf_path)

print("\n\n=== FULL TEXT LENGTH ===")
print(f"{len(text)} characters extracted")
print(f"Roughly {len(text.split())} words")

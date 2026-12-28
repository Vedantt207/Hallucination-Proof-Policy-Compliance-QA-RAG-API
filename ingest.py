import os
import fitz  # PyMuPDF
import chromadb

DOCS_DIR = "docs"
DB_DIR = "chroma_db"
CHUNK_SIZE = 800      # characters per chunk
CHUNK_OVERLAP = 150   # overlap so sentences aren't cut cleanly in half


def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    chunks = []
    start = 0
    while start < len(text):
        end = start + size
        chunk = text[start:end].strip()
        if len(chunk) > 50:  # skip tiny headers or blank page numbers
            chunks.append(chunk)
        start += size - overlap
    return chunks


def ingest_pdfs():
    client = chromadb.PersistentClient(path=DB_DIR)
    # Reset collection if re-running so you don't store duplicate chunks
    try:
        client.delete_collection("policy_docs")
    except Exception:
        pass
    collection = client.create_collection(name="policy_docs")

    ids, documents, metadatas = [], [], []

    for filename in os.listdir(DOCS_DIR):
        if not filename.lower().endswith(".pdf"):
            continue
        pdf_path = os.path.join(DOCS_DIR, filename)
        doc = fitz.open(pdf_path)

        for page_num, page in enumerate(doc, start=1):
            text = page.get_text("text")
            for idx, chunk in enumerate(chunk_text(text)):
                chunk_id = f"{filename}_p{page_num}_c{idx}"
                ids.append(chunk_id)
                documents.append(chunk)
                metadatas.append({"source": filename, "page": page_num})

        print(f"[OK] Read {filename} ({len(doc)} pages)")

    # Add in small batches so your laptop RAM stays low
    batch_size = 100
    for i in range(0, len(ids), batch_size):
        collection.add(
            ids=ids[i : i + batch_size],
            documents=documents[i : i + batch_size],
            metadatas=metadatas[i : i + batch_size],
        )

    print(f"\nIndexed {len(ids)} chunks into '{DB_DIR}/'.")

    # Quick sanity test right away
    test_query = "What is the cooling-off period or KYC requirement?"
    results = collection.query(query_texts=[test_query], n_results=2)
    print(f"\nTest Search: '{test_query}'")
    for doc_text, meta in zip(results["documents"][0], results["metadatas"][0]):
        print(f"-> [{meta['source']} | Page {meta['page']}]: {doc_text[:180]}...\n")


if __name__ == "__main__":
    ingest_pdfs()
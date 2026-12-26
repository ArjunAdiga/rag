import os
import chromadb
from chromadb.utils import embedding_functions
from dotenv import load_dotenv
from pypdf import PdfReader

load_dotenv()

PDF_FOLDER = "./docs"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
BATCH_SIZE = 64

embed_fn = embedding_functions.OpenAIEmbeddingFunction(
    api_key=os.getenv("API_KEY"),
    api_base=os.getenv("BASE_URL"),
    model_name=os.getenv("EMBED_MODEL"),
)

chroma = chromadb.PersistentClient(path="./chromadbStorage")
collection = chroma.get_or_create_collection(
    name="gushwork",
    embedding_function=embed_fn,
    configuration={"hnsw": {"space": "cosine"}},
)


def split_text(text, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    chunks, start = [], 0
    while start < len(text):
        piece = text[start : start + size].strip()
        if piece:
            chunks.append(piece)
        start += size - overlap
    return chunks


def load_pdf_chunks(folder):
    ids, documents, metadatas = [], [], []
    for filename in sorted(os.listdir(folder)):
        if not filename.lower().endswith(".pdf"):
            continue
        reader = PdfReader(os.path.join(folder, filename))
        for page_no, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            for i, chunk in enumerate(split_text(text)):
                ids.append(f"{filename}_p{page_no}_c{i}")
                documents.append(chunk)
                metadatas.append({"source": filename, "page": page_no, "chunk": i})
    return ids, documents, metadatas


if __name__ == "__main__":
    ids, documents, metadatas = load_pdf_chunks(PDF_FOLDER)
    print(f"Loaded {len(documents)} chunks")
    for i in range(0, len(ids), BATCH_SIZE):
        collection.upsert(
            ids=ids[i : i + BATCH_SIZE],
            documents=documents[i : i + BATCH_SIZE],
            metadatas=metadatas[i : i + BATCH_SIZE],
        )
    print("Done")

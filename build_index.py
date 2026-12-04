"""Rebuild the search index from the published, ordered MedlinePlus chunks."""
from pathlib import Path
import faiss
import pandas as pd
from sentence_transformers import SentenceTransformer

base = Path(__file__).resolve().parent / "knowledge_base"
chunks = pd.read_json(base / "medical_chunks.json")
documents = (chunks["title"] + ": " + chunks["text"]).tolist()
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
embeddings = model.encode(documents, batch_size=32, show_progress_bar=True,
                          normalize_embeddings=True, convert_to_numpy=True).astype("float32")
index = faiss.IndexFlatIP(embeddings.shape[1])
index.add(embeddings)
faiss.write_index(index, str(base / "medical_index.faiss"))
print(f"Indexed {index.ntotal} chunks with {index.d} dimensions.")

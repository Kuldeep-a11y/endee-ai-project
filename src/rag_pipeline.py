import os
import json
import time
import pickle
import numpy as np

def chunk_text(text: str, chunk_size: int = 100, overlap: int = 20) -> list[str]:
    if not text:
        return []
    chunks = []
    i = 0
    while i < len(text):
        chunk = text[i:i + chunk_size]
        chunks.append(chunk)
        if i + chunk_size >= len(text):
            break
        i += chunk_size - overlap
    return chunks

def load_documents(dir_path: str) -> list[dict]:
    docs = []
    if not os.path.isdir(dir_path):
        return docs
    for filename in os.listdir(dir_path):
        filepath = os.path.join(dir_path, filename)
        if not os.path.isfile(filepath):
            continue
        if filename.endswith(".txt") or filename.endswith(".md"):
            with open(filepath, "r", encoding="utf-8") as f:
                docs.append({"content": f.read(), "filename": filename})
        elif filename.endswith(".json"):
            with open(filepath, "r", encoding="utf-8") as f:
                try:
                    data = json.load(f)
                    if "content" in data:
                        docs.append({"content": data["content"], "filename": filename})
                except Exception:
                    pass
    return docs

def build_context(results: list[dict]) -> str:
    if not results:
        return ""
    parts = []
    for r in results:
        meta = r.get("meta", {})
        text = meta.get("text", "")
        parts.append(text)
    return "\n---\n".join(parts)

def _answer_heuristic(query: str, context: str) -> str:
    if not context.strip():
        return "No relevant context found."
    return f"Based on the context, here is a summary relevant to '{query}':\n\n{context[:500]}..."

class Embedder:
    def __init__(self):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer("all-MiniLM-L6-v2")

    def embed_one(self, text: str) -> list[float]:
        return self.model.encode(text, normalize_embeddings=True).tolist()

    def embed(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(texts, normalize_embeddings=True)

class SmartDocQA:
    def __init__(self, db_path=".local_db.pkl"):
        self.db_path = db_path
        self.embedder = Embedder()
        self.vectors = np.empty((0, 384), dtype=np.float32)
        self.chunks = []
        if os.path.exists(self.db_path):
            with open(self.db_path, "rb") as f:
                data = pickle.load(f)
                self.vectors = data.get("vectors", self.vectors)
                self.chunks = data.get("chunks", [])

    def _save(self):
        with open(self.db_path, "wb") as f:
            pickle.dump({"vectors": self.vectors, "chunks": self.chunks}, f)

    def ingest(self, docs_dir: str) -> int:
        docs = load_documents(docs_dir)
        new_chunks = []
        for d in docs:
            text_chunks = chunk_text(d["content"], chunk_size=500, overlap=50)
            for i, tc in enumerate(text_chunks):
                new_chunks.append({
                    "text": tc,
                    "filename": d["filename"],
                    "chunk_index": i
                })
        
        if not new_chunks:
            return 0
            
        texts_to_embed = [c["text"] for c in new_chunks]
        new_vectors = self.embedder.embed(texts_to_embed)
        
        self.chunks.extend(new_chunks)
        if self.vectors.shape[0] == 0:
            self.vectors = new_vectors
        else:
            self.vectors = np.vstack([self.vectors, new_vectors])
        self._save()
        return len(new_chunks)

    def ask(self, query: str, top_k: int = 5, return_sources: bool = False):
        start_t = time.time()
        
        if len(self.chunks) == 0:
            ans = _answer_heuristic(query, "")
            res = {"answer": ans, "sources": [], "latency_ms": int((time.time() - start_t) * 1000)}
            return res if return_sources else res["answer"]
            
        q_vec = self.embedder.embed_one(query)
        q_vec = np.array(q_vec, dtype=np.float32)
        
        scores = np.dot(self.vectors, q_vec)
        top_k = min(top_k, len(scores))
        top_indices = np.argsort(scores)[::-1][:top_k]
        
        results = []
        sources_set = set()
        for i in top_indices:
            chunk = self.chunks[i]
            results.append({"meta": {"filename": chunk["filename"], "text": chunk["text"]}})
            sources_set.add(chunk["filename"])
            
        context = build_context(results)
        
        openai_key = os.environ.get("OPENAI_API_KEY")
        if openai_key:
            try:
                import openai
                client = openai.OpenAI(api_key=openai_key)
                response = client.chat.completions.create(
                    model="gpt-4o-mini",
                    messages=[
                        {"role": "system", "content": "You are a helpful assistant answering from context."},
                        {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {query}"}
                    ]
                )
                answer = response.choices[0].message.content
            except Exception as e:
                answer = _answer_heuristic(query, context)
        else:
            answer = _answer_heuristic(query, context)
            
        res = {
            "answer": answer,
            "sources": list(sources_set),
            "latency_ms": int((time.time() - start_t) * 1000)
        }
        return res if return_sources else res["answer"]

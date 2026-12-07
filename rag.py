"""rag.py -- retrieval-augmented policy assistant (chunk -> embed -> store -> retrieve -> answer).

Embeddings: Chroma's built-in ONNXMiniLM_L6_V2 (the all-MiniLM-L6-v2 model without PyTorch).
The model downloads once (~80 MB) on first use and is cached afterwards.
"""
import glob
import os
import uuid

import chromadb
from chromadb.utils import embedding_functions

import mock_llm
from llm_client import call_llm

POLICY_DIR = os.path.join("data", "policies")
FALLBACK = "I don't have enough information to answer that."
GROUNDED_SYSTEM = ("POLICY ASSISTANT. Answer using only the context below. "
                   "If the context does not contain the answer, say you do not have enough information.")
UNGROUNDED_SYSTEM = "POLICY ASSISTANT. Answer the question."

_EF = None


def embedder():
    """Create (once) and return the embedding function; reused by every collection."""
    global _EF
    if _EF is None:
        _EF = embedding_functions.ONNXMiniLM_L6_V2()
    return _EF


def chunk_text(text, size=400, overlap=60):
    """Split text into overlapping character chunks.

    Chunks start at 0, size-overlap, 2*(size-overlap) ... and each is text[start:start+size].
    A start position is used only while start + overlap < len(text), so the last chunk is never
    just a repeat of text the previous chunk already covered.
    """
    chunks, start = [], 0
    while start + overlap < len(text):
        chunks.append(text[start:start + size])
        start += size - overlap
    return chunks


def load_policies():
    """Return {file_name: full_text} for every .txt file in data/policies (sorted by name)."""
    return {os.path.basename(p): open(p).read() for p in sorted(glob.glob(os.path.join(POLICY_DIR, "*.txt")))}


class PolicyIndex:
    """An in-memory Chroma collection of policy chunks, plus retrieve() and answer()."""

    def __init__(self, size=400, overlap=60, threshold=None):
        """Chunk the policy files, embed them, and store them with cosine distance.

        threshold: minimum top-1 similarity for answer() to call the model (None = no rejection).
        """
        self.threshold, self.size, self.overlap = threshold, size, overlap
        client = chromadb.Client()                                       # in-memory
        # cosine distance must be set explicitly: Chroma's default is squared L2
        # unique name: chromadb.Client() instances in one process share the same in-memory store
        self.col = client.create_collection(f"policies_{size}_{overlap}_{uuid.uuid4().hex[:8]}", embedding_function=embedder(),
                                            configuration={"hnsw": {"space": "cosine"}})
        ids, docs, metas = [], [], []
        for name, text in load_policies().items():
            for i, ch in enumerate(chunk_text(text, size, overlap)):
                ids.append(f"{name}::{i}"); docs.append(ch); metas.append({"source": name, "chunk": i})
        self.col.add(ids=ids, documents=docs, metadatas=metas)
        self.n_chunks = len(ids)

    def retrieve(self, query, k=3):
        """Return the k most similar chunks as dicts {source, similarity, text}; similarity = 1 - cosine distance."""
        r = self.col.query(query_texts=[query], n_results=k)
        return [{"source": m["source"], "similarity": 1 - d, "text": t}
                for m, d, t in zip(r["metadatas"][0], r["distances"][0], r["documents"][0])]

    def answer(self, question, grounded=True):
        """Answer a policy question.

        grounded=True : reject (fixed fallback sentence, NO model call) when the best similarity is below the
                        threshold; otherwise send the retrieved chunks as CONTEXT and ask the model to use only them.
        grounded=False: ask the model with no context and no rejection (shows confident invention).
        Returns (answer_text, sources).
        """
        if not grounded:
            msgs = [{"role": "system", "content": UNGROUNDED_SYSTEM}, {"role": "user", "content": question}]
            return call_llm(msgs), []
        hits = self.retrieve(question)
        if self.threshold is not None and hits[0]["similarity"] < self.threshold:
            return FALLBACK, []
        context = "\n\n".join(f"[{h['source']}]\n{h['text']}" for h in hits)
        msgs = [{"role": "system", "content": GROUNDED_SYSTEM},
                {"role": "user", "content": f"CONTEXT:\n{context}\nQUESTION:\n{question}"}]
        return call_llm(msgs), [h["source"] for h in hits]

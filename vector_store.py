from typing import List, Tuple
import faiss
import numpy as np
import os
import json

class FaissVectorStore:
    def __init__(self, dim: int, index_path: str = None):
        self.dim = dim
        self.index = faiss.IndexFlatL2(dim)
        self.metadatas = []
        self.index_path = index_path

    def add(self, vectors: List[List[float]], metadatas: List[dict]):
        arr = np.array(vectors).astype('float32')
        self.index.add(arr)
        self.metadatas.extend(metadatas)

    def save(self, folder: str):
        os.makedirs(folder, exist_ok=True)
        index_file = os.path.join(folder, 'index.faiss')
        meta_file = os.path.join(folder, 'metadatas.json')
        faiss.write_index(self.index, index_file)
        with open(meta_file, 'w', encoding='utf-8') as f:
            json.dump(self.metadatas, f)

    @classmethod
    def load(cls, folder: str):
        index_file = os.path.join(folder, 'index.faiss')
        meta_file = os.path.join(folder, 'metadatas.json')
        if not os.path.exists(index_file):
            raise FileNotFoundError(index_file)
        index = faiss.read_index(index_file)
        with open(meta_file, 'r', encoding='utf-8') as f:
            metadatas = json.load(f)
        inst = cls(dim=index.d)
        inst.index = index
        inst.metadatas = metadatas
        inst.index_path = folder
        return inst

    def query(self, vector: List[float], top_k: int = 5):
        x = np.array([vector]).astype('float32')
        D, I = self.index.search(x, top_k)
        results = []
        for dist, idx in zip(D[0], I[0]):
            if idx < 0:
                continue
            results.append({"score": float(dist), "metadata": self.metadatas[idx], "index": int(idx)})
        return results

from typing import List, Optional
from embedder import BaseEmbedder
from vector_store import FaissVectorStore
import os
import json
import requests


class RAGChat:
    def __init__(self, embedder: BaseEmbedder, vector_store: Optional[FaissVectorStore] = None):
        self.embedder = embedder
        self.vs = vector_store

    def build_index(self, texts_with_meta: List[tuple], index_folder: str):
        texts = [t for t, m in texts_with_meta]
        metadatas = [m for t, m in texts_with_meta]
        vectors = self.embedder.embed_texts(texts)
        dim = len(vectors[0]) if vectors else 0
        vs = FaissVectorStore(dim=dim)
        vs.add(vectors, metadatas)
        vs.save(index_folder)
        self.vs = vs

    def load_index(self, index_folder: str):
        self.vs = FaissVectorStore.load(index_folder)

    def _build_prompt(self, question: str, contexts: List[str]) -> str:
        prompt = "You are a helpful assistant. You should adapt your answer in appropriate language used by the user. Use the following context to answer the question.\n\nContext:\n"
        for c in contexts:
            prompt += c + "\n---\n"
        prompt += "\nQuestion:\n" + question
        return prompt

    def query(self,
          question: str,
          top_k: int = 5,
          use_openai_llm: bool = False,
          openai_api_key: Optional[str] = None,
          use_local_ollama: bool = True,
          ollama_url: str = "http://localhost:11434",
          ollama_model: str = "gemma3:1b") -> str:
        # 1. Embed and retrieve context
        q_vec = self.embedder.embed_texts([question])[0]
        hits = self.vs.query(q_vec, top_k=top_k)
        contexts = [h["metadata"].get("text", "") for h in hits if "metadata" in h]
        prompt = self._build_prompt(question, contexts)

        # 2. OpenAI path
        if use_openai_llm and openai_api_key:
            import openai
            openai.api_key = openai_api_key
            resp = openai.ChatCompletion.create(
                model="gpt-4o",
                messages=[{"role": "user", "content": prompt}],
                max_tokens=512
            )
            return resp.choices[0].message["content"]

        # 3. Ollama path
        if use_local_ollama:
            try:
                url = f"{ollama_url}/api/generate"
                payload = {
                    "model": ollama_model,
                    "prompt": prompt,
                    "stream": True
                }
                headers = {"Content-Type": "application/json"}
                resp = requests.post(url, json=payload, headers=headers, stream=True)

                if resp.status_code != 200:
                    raise RuntimeError(f"Ollama call failed: {resp.status_code} {resp.text}")

                output = ""
                for line in resp.iter_lines():
                    if not line:
                        continue
                    try:
                        obj = json.loads(line.decode("utf-8"))
                        output += obj.get("response", "")
                    except json.JSONDecodeError:
                        continue
                return output.strip()
            except Exception as e:
                return f"[Ollama error: {e}]\n\n" + prompt

        # 4. Fallback: just return prompt
        return prompt

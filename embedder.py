from typing import List
import os
import numpy as np

class BaseEmbedder:
    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        raise NotImplementedError()


class LocalEmbedder(BaseEmbedder):
    """Uses sentence-transformers (SBERT) for embeddings."""
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name)

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        embs = self.model.encode(texts, show_progress_bar=False, convert_to_numpy=True)
        return embs.tolist()


class OpenAIEmbedder(BaseEmbedder):
    def __init__(self, api_key: str, model: str = "text-embedding-3-small"):
        import openai
        openai.api_key = api_key
        self.model = model

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        import openai
        batch_size = 16
        embs = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i+batch_size]
            resp = openai.Embedding.create(model=self.model, input=batch)
            for d in resp.data:
                embs.append(d.embedding)
        return embs


class HuggingFaceEmbedder(BaseEmbedder):
    """Embeddings using a HuggingFace transformer model (e.g., qwen embeddings if available).
    This uses mean pooling over the last hidden state. Requires `transformers` and `torch`.
    """
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        from transformers import AutoTokenizer, AutoModel
        import torch
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        self.model.eval()

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        embs = []
        for t in texts:
            inputs = self.tokenizer(t, return_tensors='pt', truncation=True, max_length=512)
            with self.torch.no_grad():
                out = self.model(**inputs)
                token_emb = out.last_hidden_state  # (1, seq_len, dim)
                attention_mask = inputs.get('attention_mask')
                if attention_mask is None:
                    pooled = token_emb.mean(dim=1)
                else:
                    mask = attention_mask.unsqueeze(-1).expand(token_emb.size()).float()
                    masked = token_emb * mask
                    summed = masked.sum(1)
                    counts = mask.sum(1).clamp(min=1e-9)
                    pooled = summed / counts
                embs.append(pooled.squeeze().cpu().numpy().tolist())
        return embs

import numpy as np
import pandas as pd 
import torch
from transformers import AutoConfig, AutoTokenizer, BertModel
from transformers.utils import cached_file
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

MODEL_NAME = "indobenchmark/indobert-base-p1"

class SemanticItemMatcher:
    def __init__(self, csv_path: str = "data/dataset_barang.csv"):
        self.csv_path = csv_path
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        config = AutoConfig.from_pretrained(MODEL_NAME)
        ckpt_path = cached_file(MODEL_NAME, "pytorch_model.bin")
        state_dict = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        self.model = BertModel.from_pretrained(None, config=config, state_dict=state_dict)
        del state_dict
        self.model.eval()
        self.tfidf = TfidfVectorizer(ngram_range=(1, 2))
        self.refresh_database()

    def get_embedding(self, text: str) -> np.ndarray:
        inputs = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=128, padding=True)
        with torch.no_grad():
            outputs = self.model(**inputs)
        attention_mask = inputs["attention_mask"]
        token_embeddings = outputs.last_hidden_state
        input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
        sum_embeddings = torch.sum(token_embeddings * input_mask_expanded, 1)
        sum_mask = torch.clamp(input_mask_expanded.sum(1), min=1e-9)
        return (sum_embeddings / sum_mask).squeeze().numpy()

    def _build_rich_text(self, row) -> str:
        # Menekankan nama barang dan warna agar tidak kalah oleh panjang kalimat
        return f"{row['item_name']} {row['color']} {row['item_name']} {row['color']} {row['location']} {row['description']}"

    def refresh_database(self):
        self.df = pd.read_csv(self.csv_path)
        self.df_found = self.df[self.df["report_type"] == "found"].reset_index(drop=True)

        if len(self.df_found) > 0:
            corpus = [self._build_rich_text(row) for _, row in self.df_found.iterrows()]
            self.found_embeddings = np.vstack([self.get_embedding(text) for text in corpus])
            self.found_tfidf = self.tfidf.fit_transform(corpus)
        else:
            self.found_embeddings = np.array([])
            self.found_tfidf = None

    def search_matches(self, query_text: str, top_k: int = 3) -> pd.DataFrame:
        if len(self.df_found) == 0:
            return pd.DataFrame()

        # Skor Kemiripan Semantik IndoBERT
        query_vec = self.get_embedding(query_text).reshape(1, -1)
        bert_scores = cosine_similarity(query_vec, self.found_embeddings)[0]

        # skor kemiripan tf-idf (untuk warna, benda dan lokasi)
        query_tfidf = self.tfidf.transform([query_text])
        tfidf_scores = cosine_similarity(query_tfidf, self.found_tfidf)[0]

        # Hybrid score (60% IndoBERT + 40% TF-IDF)
        hybrid_scores = (0.6 * bert_scores) + (0.4 * tfidf_scores)

        top_indices = np.argsort(hybrid_scores)[::-1][:top_k]
        results = self.df_found.iloc[top_indices].copy()
        results["similarity_score"] = hybrid_scores[top_indices]
        results["bert_score"] = bert_scores[top_indices]
        return results  
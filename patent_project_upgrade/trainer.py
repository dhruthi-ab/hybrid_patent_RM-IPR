"""Leakage-aware Sentence Transformer fine-tuning.

Compatibility: PatentModelTrainer.train(...) returns the keys consumed by app.py.
Legacy triplets without split/provenance metadata are rejected by default.
"""
from __future__ import annotations
import json, os, random, time
from pathlib import Path
from typing import Dict, List
import numpy as np
import pandas as pd
import torch
from sentence_transformers import InputExample, SentenceTransformer
from sentence_transformers.losses import TripletLoss
from torch.utils.data import DataLoader
from search_engine import patent_tokenize

class LossTrackingLoss(torch.nn.Module):
    def __init__(self, base_loss):
        super().__init__()
        self.base_loss = base_loss
        self.step_losses: List[float] = []
    def forward(self, sentence_features, labels):
        loss = self.base_loss(sentence_features, labels)
        self.step_losses.append(float(loss.detach().cpu().item()))
        return loss

class PatentModelTrainer:
    def __init__(self, base_model_name="sentence-transformers/all-MiniLM-L6-v2",
                 output_dir="models/patent_hybrid_finetuned", seed=42):
        self.base_model_name = base_model_name
        self.output_dir = output_dir
        self.seed = int(seed)

    def load_triplets(self, path="data/patent_training_pairs.json",
                      allow_legacy_data=False):
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Training pairs not found: {path}")
        raw = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(raw, list):
            raise ValueError("Training JSON must be a list of triplet objects.")
        examples = []
        for i, item in enumerate(raw):
            if not isinstance(item, dict):
                continue
            if not allow_legacy_data and item.get("split") != "train":
                raise ValueError(
                    f"Training record {i} has no split='train'. Rebuild a leakage-free "
                    "training set; legacy benchmark-derived pairs are not accepted."
                )
            anchor = str(item.get("anchor", "")).strip()
            positive = str(item.get("positive", "")).strip()
            negative = str(item.get("negative", "")).strip()
            if not (anchor and positive and negative):
                continue
            if item.get("positive_id") and item.get("negative_id") and item["positive_id"] == item["negative_id"]:
                raise ValueError(f"Record {i}: positive_id equals negative_id.")
            examples.append(InputExample(texts=[anchor, positive, negative]))
        if not examples:
            raise ValueError("No valid triplets. Each needs anchor, positive, negative, and split='train'.")
        return examples

    @staticmethod
    def mine_bm25_hard_negatives(patents_df: pd.DataFrame, positive_pairs: List[Dict],
                                 top_n_candidates: int = 20) -> List[Dict]:
        from rank_bm25 import BM25Okapi
        required = {"patent_id", "text"}
        if not required.issubset(patents_df.columns):
            raise ValueError(f"patents_df must contain {sorted(required)}")
        tokenized = [patent_tokenize(x) for x in patents_df["text"].fillna("")]
        if not tokenized:
            return []
        bm25 = BM25Okapi(tokenized)
        rows = []
        for item in positive_pairs:
            positive_id = str(item.get("positive_id", "")).strip()
            if not positive_id:
                raise ValueError("Hard-negative mining requires positive_id for every pair.")
            anchor = str(item.get("anchor", "")).strip()
            positive = str(item.get("positive", "")).strip()
            tokens = patent_tokenize(anchor)
            if not tokens or not positive:
                continue
            scores = bm25.get_scores(tokens)
            chosen = None
            for idx in np.argsort(-scores)[:max(1, int(top_n_candidates))]:
                candidate = patents_df.iloc[int(idx)]
                candidate_id = str(candidate["patent_id"]).strip()
                if candidate_id == positive_id or not candidate_id:
                    continue
                if str(candidate["text"]).strip() == positive:
                    continue
                chosen = candidate
                break
            if chosen is not None:
                rows.append({
                    "anchor": anchor, "positive": positive,
                    "negative": str(chosen["text"]),
                    "positive_id": positive_id,
                    "negative_id": str(chosen["patent_id"]),
                    "split": "train",
                    "negative_mining": "bm25",
                })
        return rows

    def train(self, dataset_path="data/patent_training_pairs.json", epochs=2,
              batch_size=4, warmup_steps=5, allow_legacy_data=False):
        if int(epochs) < 1 or int(batch_size) < 2:
            raise ValueError("epochs must be >=1 and batch_size must be >=2.")
        random.seed(self.seed); np.random.seed(self.seed); torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)
        examples = self.load_triplets(dataset_path, allow_legacy_data=allow_legacy_data)
        os.makedirs(self.output_dir, exist_ok=True)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = SentenceTransformer(self.base_model_name, device=device)
        loader = DataLoader(examples, shuffle=True, batch_size=batch_size)
        base_loss = TripletLoss(model=model)
        tracker = LossTrackingLoss(base_loss)
        start = time.time()
        model.fit(
            train_objectives=[(loader, tracker)],
            epochs=int(epochs),
            warmup_steps=int(warmup_steps),
            show_progress_bar=True,
            output_path=self.output_dir,
        )
        elapsed = round(time.time() - start, 2)
        if not tracker.step_losses:
            raise RuntimeError("Training completed without recorded loss values; refusing to fabricate a curve.")
        # SentenceTransformer.fit does not expose epoch boundaries to this wrapper.
        # Report the genuine step series; do not invent epoch averages.
        curve = [{"step": i + 1, "loss": round(float(v), 6)}
                 for i, v in enumerate(tracker.step_losses)]
        metadata = {
            "base_model": self.base_model_name, "seed": self.seed,
            "epochs": int(epochs), "batch_size": int(batch_size),
            "warmup_steps": int(warmup_steps), "device": device,
            "training_samples": len(examples), "elapsed_seconds": elapsed,
            "loss_curve_type": "observed_step_loss",
        }
        Path(self.output_dir, "training_metadata.json").write_text(
            json.dumps(metadata, indent=2), encoding="utf-8")
        return {
            "output_dir": self.output_dir, "epochs": int(epochs),
            "training_samples": len(examples), "elapsed_seconds": elapsed,
            "loss_curve": curve, "status": "Success", "device": device,
            "metadata": metadata,
        }

if __name__ == "__main__":
    result = PatentModelTrainer().train(epochs=1)
    print(json.dumps(result, indent=2))

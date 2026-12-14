import json
import os
import re
import math
from datetime import datetime

import numpy as np


class Gallery:
    def __init__(self):
        self.gallery_name = ""
        self.description = ""
        self.created_date = datetime.now().strftime("%Y-%m-%d")
        self.images = []


class RecommenderSystem:
    # Nombre de veïns que es guarden per imatge i mida dels blocs.
    CACHE_K = 100
    BLOCK = 128
    CANDIDATES = 48
    STOP_WORDS = frozenset("a an the of in on at to for with and or is are by from as it its this that into very".split())

    def __init__(self, vectors_path: str, image_data=None, image_id=None):
        self.vectors_path = vectors_path
        self.image_data = image_data
        self.image_id = image_id
        self.vectors = {}
        self._text_vectors = {}
        self._json_prompts = {}
        with open(vectors_path, encoding="utf-8") as f:
            raw = json.load(f)
        for key, entry in raw.get("vectors", raw).items():
            if not isinstance(entry, dict) or not entry.get("image_embedding"):
                continue
            key = str(key)
            self.vectors[key] = entry["image_embedding"]
            if entry.get("text_embedding"):
                self._text_vectors[key] = entry["text_embedding"]
            if isinstance(entry.get("prompt"), str):
                self._json_prompts[key] = entry["prompt"]
        self._ready = False
        self._prompt_cache = {}
        self._aliases = {}
        self._metadata_keys = {}
        self._transition_cache = {}

    @staticmethod
    def _stem(value):
        return os.path.splitext(os.path.basename(str(value).replace('\\', '/')))[0]

    @staticmethod
    def cosine_similarity(vec_a, vec_b):
        dot = sum(a * b for a, b in zip(vec_a, vec_b))
        norm_a = math.sqrt(sum(a * a for a in vec_a))
        norm_b = math.sqrt(sum(b * b for b in vec_b))
        return dot / (norm_a * norm_b) if norm_a and norm_b else 0.0

    @staticmethod
    def _normalize(matrix):
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        return np.divide(matrix, norms, out=np.zeros_like(matrix), where=norms > 0)

    def _build_aliases(self):
        # Conservem les claus del JSON i admetem també UUIDs de les metadades.
        stems = {}
        for key in self.uuids:
            stems.setdefault(self._stem(key), []).append(key)
        data = getattr(self.image_data, 'data', None)
        if data is None and isinstance(self.image_data, dict):
            data = self.image_data
        if not hasattr(data, 'keys'):
            return
        for uid in data.keys():
            key = str(uid)
            if key not in self.index:
                try:
                    filename = self.image_data.get_filename(uid)
                except (AttributeError, KeyError, TypeError, ValueError):
                    filename = None
                if not filename:
                    continue
                matches = stems.get(self._stem(filename), [])
                if len(matches) != 1:
                    continue
                key = matches[0]
            self._aliases[str(uid)] = key
            self._metadata_keys[key] = uid

    def _resolve(self, uid):
        uid = str(uid)
        if uid in self.index:
            return self.index[uid]
        key = self._aliases.get(uid)
        return self.index.get(key)

import heapq
import json
import math
import os
import random
import re
from array import array
from datetime import datetime
from operator import mul


class Gallery:
    def __init__(self):
        self.gallery_name = ""
        self.description = ""
        self.created_date = datetime.now().strftime("%Y-%m-%d")
        self.images = []


PROJ_DIM = 64
N_CANDIDATES = 600
GRAPH_K = 500
MAX_EXPANSIONS = 300
GUIDE = 3.0
SEED = 12345


class RecommenderSystem:

    def __init__(self, vectors_path: str, image_data=None, image_id=None):
        self.vectors_path = vectors_path
        self.image_data = image_data
        self.image_id = image_id
        self.vectors = {}
        self._text_vectors = {}
        self._json_prompts = {}
        with open(vectors_path, encoding="utf-8") as f:
            raw = json.load(f)
        raw = raw.get("vectors", raw)
        for uuid, entry in raw.items():
            emb = entry.get("image_embedding") if isinstance(entry, dict) else None
            if emb:
                self.vectors[str(uuid)] = emb
                if entry.get("text_embedding"):
                    self._text_vectors[str(uuid)] = entry["text_embedding"]
                if isinstance(entry.get("prompt"), str):
                    self._json_prompts[str(uuid)] = entry["prompt"]
        del raw
        self.graph_k = GRAPH_K
        self.path_mode = "hops"
        self.weighted_cap = 400
        self.capped = False
        self._ready = False
        self._prompt_cache = {}
        self._stems = None
        self._neighbor_cache = {}

    def preprocess(self):
        self.uuids = list(self.vectors.keys())
        self.index = {u: i for i, u in enumerate(self.uuids)}
        self.dim = len(self.vectors[self.uuids[0]]) if self.uuids else 0

        self.full = []
        for u in self.uuids:
            v = self.vectors[u]
            norm = sum(x * x for x in v) ** 0.5
            if len(v) != self.dim or not norm:
                self.full.append(array("f", [0.0] * self.dim))
            else:
                self.full.append(array("f", [x / norm for x in v]))

        rng = random.Random(SEED)
        proj = [array("f", [rng.gauss(0.0, 1.0) for _ in range(self.dim)])
                for _ in range(PROJ_DIM)]
        self.red = [array("f", [sum(map(mul, v, row)) for row in proj]) for v in self.full]
        self._neighbor_cache = {}
        # Índex textual per a les transicions (no afecta la fase 2).
        self.text = []
        for i, u in enumerate(self.uuids):
            v = self._text_vectors.get(u)
            norm = math.sqrt(sum(x*x for x in v)) if v else 0
            self.text.append(array("f", (x/norm for x in v)) if norm else None)
        self.prompts = [self._prompt(u) for u in self.uuids]
        self.tokens = [self._tokens(s) for s in self.prompts]
        self._aliases = {str(uid): self.index[stem] for stem, uid in self._stem_map().items() if stem in self.index}
        self._ready = True

    @staticmethod
    def cosine_similarity(vec_a, vec_b):
        dot = sum(a * b for a, b in zip(vec_a, vec_b))
        norm_a = sum(a * a for a in vec_a) ** 0.5
        norm_b = sum(b * b for b in vec_b) ** 0.5
        return dot / (norm_a * norm_b) if norm_a and norm_b else 0.0

    def _neighbors(self, i, k):
        """Els k veins mes semblants a la imatge i: llista de (similitud, index)."""
        key = (i, k)
        if key in self._neighbor_cache:
            return self._neighbor_cache[key]
        q = self.red[i]
        scores = [sum(map(mul, q, r)) for r in self.red]
        cand = heapq.nlargest(max(N_CANDIDATES, 3 * k) + 1, range(len(scores)), key=scores.__getitem__)
        qv = self.full[i]
        exact = [(sum(map(mul, qv, self.full[j])), j) for j in cand if j != i]
        top = heapq.nlargest(k, exact)
        self._neighbor_cache[key] = top
        return top

    def find_similar_images(self, query_uuid: str, k: int = 10) -> Gallery:
        if not self._ready:
            self.preprocess()
        gallery = Gallery()
        i = self.index.get(str(query_uuid), self._aliases.get(str(query_uuid)))
        if i is None:
            return gallery
        gallery.images = [self.uuids[j] for _, j in self._neighbors(i, k)]
        return gallery

    def _stem_map(self):
        if self._stems is None:
            self._stems = {}
            data = getattr(self.image_data, "data", None) or {}
            for u in list(data.keys()):
                try:
                    f = self.image_data.get_filename(u)
                    if f:
                        self._stems[os.path.splitext(os.path.basename(str(f)))[0]] = u
                except Exception:
                    pass
        return self._stems

    def _prompt(self, uuid):
        if uuid in self._prompt_cache:
            return self._prompt_cache[uuid]
        p = ""
        if self.image_data is not None:
            for key in (uuid, self._stem_map().get(uuid)):
                if key is None:
                    continue
                try:
                    r = self.image_data.get_prompt(key)
                except Exception:
                    r = None
                if r:
                    p = r if isinstance(r, str) else str(r)
                    break
        p = p or self._json_prompts.get(uuid, "")
        self._prompt_cache[uuid] = p
        return p

    STOP_WORDS = frozenset("a an the of in on at to for with and or is are by from as it its this that into very".split())

    def _tokens(self, prompt):
        return frozenset(w for w in re.findall(r"[^\W_]+", prompt.lower())
                         if len(w) > 2 and w not in self.STOP_WORDS and not w.isdigit())

    @staticmethod
    def _jaccard(a, b):
        return len(a & b) / len(a | b) if a or b else 0.0

    def _semantic(self, i, j):
        visual = sum(map(mul, self.full[i], self.full[j]))
        a, b = self.text[i], self.text[j]
        if a is not None and b is not None and len(a) == len(b):
            return 0.35 * visual + 0.65 * sum(map(mul, a, b))
        return visual

    def find_transition_prompts(self, uuid_1: str, uuid_2: str) -> list:
        if not self._ready:
            self.preprocess()
        a = self.index.get(str(uuid_1), self._aliases.get(str(uuid_1)))
        b = self.index.get(str(uuid_2), self._aliases.get(str(uuid_2)))
        if a is None or b is None:
            return []
        if a == b:
            return [self.prompts[a]]

        # Classifiquem els candidats segons la seva proximitat als extrems.
        # Cada candidat només pot pertànyer a una capa: no repetim nodes.
        similarity = self._semantic(a, b)
        steps = 2 if similarity > 0.8 else (3 if similarity > 0.55 else 4)
        layers = [[] for _ in range(steps)]
        for i in range(len(self.uuids)):
            if i in (a, b) or not self.prompts[i] or self.prompts[i] in (self.prompts[a], self.prompts[b]):
                continue
            sa = self._semantic(a, i)
            sb = self._semantic(b, i)
            ja = self._jaccard(self.tokens[a], self.tokens[i])
            jb = self._jaccard(self.tokens[b], self.tokens[i])
            sa = 0.8 * sa + 0.2 * ja
            sb = 0.8 * sb + 0.2 * jb
            # Diferència de similitud: indica si el candidat és més proper a A o B.
            progress = max(0.0, min(0.999999, 0.5 + (sb - sa) / (2 * max(0.15, 1 - similarity))))
            layer = int(progress * steps)
            target = (layer + 1) / (steps + 1)
            score = (1-target)*sa + target*sb - 0.2*abs(progress-target)
            layers[layer].append((score, i))

        # Programació dinàmica sobre un graf per capes reduït.
        states = {a: (0.0, [a])}
        for layer in layers:
            candidates = heapq.nlargest(24, layer)
            if not candidates:
                continue
            next_states = {}
            for relevance, i in candidates:
                best = None
                for j, (cost, path) in states.items():
                    if any(self.prompts[i] == self.prompts[x] for x in path):
                        continue
                    edge = 0.75*self._semantic(j, i) + 0.25*self._jaccard(self.tokens[j], self.tokens[i])
                    value = cost + edge + 0.3*relevance
                    if best is None or value > best[0]:
                        best = (value, path + [i])
                if best is not None:
                    next_states[i] = best
            if next_states:
                states = next_states
        _, path = max(states.values(), key=lambda state: state[0] + 0.75*self._semantic(state[1][-1], b) + 0.25*self._jaccard(self.tokens[state[1][-1]], self.tokens[b]))
        return [self.prompts[i] for i in path + [b]]

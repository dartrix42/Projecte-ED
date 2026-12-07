# -*- coding: utf-8 -*-
"""
RecommenderSystem.py - Fases 2 i 3 (només llibreria estàndard + Pillow).

Fase 2: top-k per cosinus amb cerca en dues etapes
        (projecció aleatòria a poques dimensions -> candidats -> càlcul exacte).
Fase 3: A* sobre un graf de k veïns més propers construït de manera mandrosa
        (només s'expandeixen els nodes que cal), amb pes d'aresta = angle entre vectors.
"""

import heapq
import json
import math
import os
import random
from array import array
from datetime import datetime
from operator import mul


class Gallery:
    """Contenidor mínim de resultats: l'atribut `images` és la llista d'UUIDs."""

    def __init__(self):
        self.gallery_name = ""
        self.description = ""
        self.created_date = datetime.now().strftime("%Y-%m-%d")
        self.images = []


# Paràmetres ajustables (compromís velocitat / precisió)
PROJ_DIM = 64
N_CANDIDATES = 600
GRAPH_K = 10           # veïns per node al graf de la Fase 3
MAX_EXPANSIONS = 300  # límit de nodes expandits per transició
ASTAR_WEIGHT = 4.0     # pes de l'heurística (més gran = més voraç i ràpid)
SEED = 12345
TRANSITION_MODE = "mean"   # "mean", "maxmin" o "path" (A* antic)


class RecommenderSystem:

    def __init__(self, vectors_path: str, image_data=None, image_id=None):
        self.vectors_path = vectors_path
        self.image_data = image_data
        self.image_id = image_id
        self.vectors = {}
        with open(vectors_path, encoding="utf-8") as f:
            raw = json.load(f)
        raw = raw.get("vectors", raw)
        for uuid, entry in raw.items():
            emb = entry.get("image_embedding") if isinstance(entry, dict) else None
            if emb:
                self.vectors[str(uuid)] = emb
        del raw
        self.transition_mode = TRANSITION_MODE
        self._ready = False
        self._prompt_cache = {}
        self._stems = None
        self._nb_cache = {}

    # ------------------------------------------------------------ preprocess
    def preprocess(self):
        """Normalitza els vectors i construeix la projecció reduïda."""
        self.uuids = list(self.vectors.keys())
        self.index = {u: i for i, u in enumerate(self.uuids)}
        self.dim = len(self.vectors[self.uuids[0]]) if self.uuids else 0

        self.full = []
        for u in self.uuids:
            v = self.vectors[u]
            if len(v) != self.dim:
                self.full.append(array("f", [0.0] * self.dim))
                continue
            n = sum(x * x for x in v) ** 0.5
            self.full.append(array("f", [x / n for x in v]) if n else array("f", [0.0] * self.dim))

        rng = random.Random(SEED)
        proj = [array("f", [rng.gauss(0.0, 1.0) for _ in range(self.dim)])
                for _ in range(PROJ_DIM)]
        self.red = [array("f", [sum(map(mul, v, row)) for row in proj]) for v in self.full]

        self._nb_cache = {}
        self._ready = True

    @staticmethod
    def cosine_similarity(vec_a, vec_b):
        dot = sum(a * b for a, b in zip(vec_a, vec_b))
        norm_a = sum(a * a for a in vec_a) ** 0.5
        norm_b = sum(b * b for b in vec_b) ** 0.5
        return dot / (norm_a * norm_b) if norm_a and norm_b else 0.0

    # ------------------------------------------------------------ veïns
    def _neighbors(self, i, k):
        """Els k veïns (sim, índex) de la imatge i, de més a menys similar, sense i."""
        key = (i, k)
        hit = self._nb_cache.get(key)
        if hit is not None:
            return hit
        q = self.red[i]
        scores = [sum(map(mul, q, r)) for r in self.red]
        cand = heapq.nlargest(N_CANDIDATES + 1, range(len(scores)), key=scores.__getitem__)
        qv = self.full[i]
        exact = [(sum(map(mul, qv, self.full[j])), j) for j in cand if j != i]
        top = heapq.nlargest(k, exact)
        self._nb_cache[key] = top
        return top

    # ------------------------------------------------------------ Fase 2
    def find_similar_images(self, query_uuid: str, k: int = 10) -> Gallery:
        if not self._ready:
            self.preprocess()
        gallery = Gallery()
        i = self.index.get(str(query_uuid))
        if i is None:
            return gallery
        gallery.images = [self.uuids[j] for _, j in self._neighbors(i, k)]
        return gallery

    # ------------------------------------------------------------ Fase 3
    def _stem_map(self):
        """{nom del fitxer sense .png: uuid d'ImageData}. Els UUIDs dels vectors poden ser els noms dels fitxers."""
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
        """Prompt d'una imatge: per UUID d'ImageData o, si no hi és, pel nom del fitxer."""
        p = self._prompt_cache.get(uuid)
        if p is not None:
            return p
        p = ""
        d = self.image_data
        if d is not None:
            for key in (uuid, self._stem_map().get(uuid)):
                if key is None:
                    continue
                try:
                    r = d.get_prompt(key)
                except Exception:
                    r = None
                if r:
                    p = r if isinstance(r, str) else str(r)
                    break
        self._prompt_cache[uuid] = p
        return p

    def find_transition_prompts(self, uuid_1: str, uuid_2: str) -> list:
        """Camí de 3 prompts: origen, imatge intermèdia i destí (com els camins de referència)."""
        if not self._ready:
            self.preprocess()
        a, b = self.index.get(str(uuid_1)), self.index.get(str(uuid_2))
        if a is None or b is None:
            return []
        if a == b:
            return [self._prompt(self.uuids[a])]
        if self.transition_mode == "path":
            path = self._astar(a, b) or [a, b]
        else:
            path = [a, self._middle(a, b, self.transition_mode), b]
        return [self._prompt(self.uuids[i]) for i in path]

    def _middle(self, a, b, mode="mean"):
        """Imatge intermèdia entre a i b.
        mean:   la més pròxima al vector mitjà de a i b.
        maxmin: la que maximitza min(cos(a,x), cos(b,x))."""
        fa, fb = self.full[a], self.full[b]
        mid_red = [x + y for x, y in zip(self.red[a], self.red[b])]
        scores = [sum(map(mul, mid_red, r)) for r in self.red]
        cand = heapq.nlargest(N_CANDIDATES + 2, range(len(scores)), key=scores.__getitem__)
        cand = [j for j in cand if j != a and j != b]
        if mode == "maxmin":
            return max(cand, key=lambda j: min(sum(map(mul, fa, self.full[j])),
                                               sum(map(mul, fb, self.full[j]))))
        mid = [x + y for x, y in zip(fa, fb)]
        return max(cand, key=lambda j: sum(map(mul, mid, self.full[j])))

    def _angle(self, i, j):
        s = sum(map(mul, self.full[i], self.full[j]))
        return math.acos(max(-1.0, min(1.0, s)))

    def _astar(self, start, goal):
        """Cerca A* ponderada (f = g + W*h): ràpida, camí gradual cap a la destinació."""
        if start == goal:
            return [start]
        g = {start: 0.0}
        parent = {start: None}
        h0 = self._angle(start, goal)
        heap = [(ASTAR_WEIGHT * h0, start)]
        closed = set()
        best_h, best_node = h0, start
        expansions = 0
        found = False
        while heap and expansions < MAX_EXPANSIONS:
            _, u = heapq.heappop(heap)
            if u in closed:
                continue
            if u == goal:
                found = True
                break
            closed.add(u)
            expansions += 1
            for sim, v in self._neighbors(u, GRAPH_K):
                w = math.acos(max(-1.0, min(1.0, sim)))
                ng = g[u] + w
                if ng < g.get(v, float("inf")):
                    g[v] = ng
                    parent[v] = u
                    hv = 0.0 if v == goal else self._angle(v, goal)
                    if hv < best_h:
                        best_h, best_node = hv, v
                    heapq.heappush(heap, (ng + ASTAR_WEIGHT * hv, v))
        end = goal if found else best_node
        path, u = [], end
        while u is not None:
            path.append(u)
            u = parent[u]
        path.reverse()
        if not found and path[-1] != goal:
            path.append(goal)
        return path
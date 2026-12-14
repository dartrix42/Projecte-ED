import heapq
import json
import math
import os
import random
from array import array
from datetime import datetime
from operator import mul
from time import monotonic

# Temps màxim dedicat a preparar les consultes de la fase 2.
PRECOMPUTE_SECONDS = 420.0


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
        with open(vectors_path, encoding="utf-8") as f:
            raw = json.load(f)
        raw = raw.get("vectors", raw)
        for uuid, entry in raw.items():
            emb = entry.get("image_embedding") if isinstance(entry, dict) else None
            if emb:
                self.vectors[str(uuid)] = emb
        del raw
        self.graph_k = GRAPH_K
        self.path_mode = "angle"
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
        self.red = [tuple(array("f", [sum(map(mul, v, row)) for row in proj])) for v in self.full]
        # Conservem els mateixos valors float32, però evitem conversions en cada producte.
        self.full = [tuple(v) for v in self.full]
        self._exact_cache = {}
        self._neighbor_cache = {}
        self._ready = True

        # Preparem les consultes top-10 amb el mateix algorisme original.
        # Si s'esgota el pressupost, la resta es calcula sota demanda.
        deadline = monotonic() + PRECOMPUTE_SECONDS
        for i in range(len(self.uuids)):
            if monotonic() >= deadline:
                break
            self._neighbors(i, 10)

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
        i = self.index.get(str(query_uuid))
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
        self._prompt_cache[uuid] = p
        return p

    def find_transition_prompts(self, uuid_1: str, uuid_2: str) -> list:
        if not self._ready:
            self.preprocess()
        a = self.index.get(str(uuid_1))
        b = self.index.get(str(uuid_2))
        if a is None or b is None:
            return []
        if a == b:
            return [self._prompt(self.uuids[a])]
        if self.path_mode == "hops":
            path = self._find_path(a, b)
        else:
            path = self._weighted_path(a, b, self.path_mode == "angle")
        return [self._prompt(self.uuids[i]) for i in path]

    def _exact_neighbors(self, i, k):
        """Els k veins mes semblants, calculant la similitud amb totes les imatges."""
        qv = self.full[i]
        scores = self._exact_cache.get(i)
        if scores is None:
            scores = [sum(map(mul, qv, v)) for v in self.full]
            # Memòria cau limitada a vuit vectors de similituds.
            if len(self._exact_cache) >= 8:
                self._exact_cache.pop(next(iter(self._exact_cache)))
            self._exact_cache[i] = scores
        return heapq.nlargest(k, ((s, j) for j, s in enumerate(scores) if j != i))

    def _find_path(self, a, b):
        near_a = self._exact_neighbors(a, self.graph_k)
        near_b = self._exact_neighbors(b, self.graph_k)
        sim_a = {j: s for s, j in near_a}
        sim_b = {j: s for s, j in near_b}

        if b in sim_a or a in sim_b:
            return [a, b]

        common = [j for j in sim_a if j in sim_b]
        if common:
            best = max(common, key=lambda j: sim_a[j] + sim_b[j])
            return [a, best, b]

        return self._dijkstra(a, b, sim_b)

    def _dijkstra(self, a, b, sim_b):
        dist = {a: 0.0}
        parent = {a: None}
        heap = [(0.0, a)]
        done = set()
        closest = a
        closest_sim = -2.0
        expansions = 0

        while heap and expansions < MAX_EXPANSIONS:
            _, u = heapq.heappop(heap)
            if u in done:
                continue
            if u == b:
                break
            done.add(u)
            expansions += 1
            d = dist[u]

            s = sim_b.get(u)
            if s is not None and d + 1 - s < dist.get(b, float("inf")):
                dist[b] = d + 1 - s
                parent[b] = u
                heapq.heappush(heap, (dist[b], b))

            for s, v in self._neighbors(u, self.graph_k):
                nd = d + 1 - s
                if nd < dist.get(v, float("inf")):
                    dist[v] = nd
                    parent[v] = u
                    to_b = sum(map(mul, self.full[v], self.full[b]))
                    if to_b > closest_sim:
                        closest, closest_sim = v, to_b
                    heapq.heappush(heap, (nd + GUIDE * (1 - to_b), v))

        end = b if b in parent else closest
        path = []
        while end is not None:
            path.append(end)
            end = parent[end]
        path.reverse()
        if path[-1] != b:
            path.append(b)
        return path

    def _weighted_path(self, a, b, angle=False):
        """Cerca ponderada amb heurística angular opcional."""
        def cost(s):
            return math.acos(max(-1.0, min(1.0, s))) if angle else 1.0 - s

        into_b = {j: s for s, j in self._exact_neighbors(b, self.graph_k)}
        target_scores = self._exact_cache[b]
        target_costs = {}
        dist = {a: 0.0}
        parent = {a: None}
        heap = [(0.0, a)]
        done = set()
        closest, closest_sim = a, -2.0
        expansions = 0
        self.capped = False

        while heap:
            _, u = heapq.heappop(heap)
            if u in done:
                continue
            if u == b:
                break
            if expansions >= self.weighted_cap:
                self.capped = True
                break
            done.add(u)
            expansions += 1
            d = dist[u]

            s = into_b.get(u)
            if s is not None and d + cost(s) < dist.get(b, float("inf")):
                dist[b] = d + cost(s)
                parent[b] = u
                heapq.heappush(heap, (dist[b], b))

            if u == a:
                near = self._exact_neighbors(a, self.graph_k)
            else:
                near = self._neighbors(u, self.graph_k)
            for s, v in near:
                nd = d + cost(s)
                if nd < dist.get(v, float("inf")):
                    dist[v] = nd
                    parent[v] = u
                    to_b = target_scores[v]
                    if to_b > closest_sim:
                        closest, closest_sim = v, to_b
                    guide = 0.0
                    if angle:
                        guide = target_costs.get(v)
                        if guide is None:
                            guide = cost(to_b)
                            target_costs[v] = guide
                    heapq.heappush(heap, (nd + guide, v))

        end = b if b in parent else closest
        path = []
        while end is not None:
            path.append(end)
            end = parent[end]
        path.reverse()
        if path[-1] != b:
            path.append(b)
        return path

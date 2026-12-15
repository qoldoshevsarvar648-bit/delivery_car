# -*- coding: utf-8 -*-
"""Chiziqlar tarmog'i grafi: eng qisqa yo'l (Dijkstra) va har bir chorrahadagi burilish.

routes.json tuzilishi:
{
  "nodes": {
    "A": {"name": "Ombor", "x": 0.0, "y": 0.0, "tag": 1, "station": true},
    "J1": {"name": "Chorraha 1", "x": 2.0, "y": 0.0, "tag": 2}
  },
  "edges": [["A", "J1"], ["J1", "B", 3.5]]      # 3-qiymat ixtiyoriy: uzunlik (m)
}
x, y - tugunning poldagi joyi (metr). Burilish yo'nalishi shu koordinatalardan hisoblanadi:
+y "yuqori", chapga burilish = soat strelkasiga teskari.
Har bir tugunda (bekat ham) polga ko'ndalang chiziq chiziladi - ESP32 uni chorraha deb sezadi.
"""
import heapq
import json
import math


class RouteError(Exception):
    pass


class RouteMap(object):
    def __init__(self, data):
        self.nodes = {}
        for nid, n in (data.get("nodes") or {}).items():
            try:
                self.nodes[str(nid)] = {"id": str(nid), "name": n.get("name", str(nid)),
                                        "x": float(n["x"]), "y": float(n["y"]),
                                        "tag": n.get("tag"), "station": bool(n.get("station", False))}
            except (KeyError, TypeError, ValueError):
                raise RouteError("Tugun '%s' da x/y yo'q yoki noto'g'ri" % nid)
        self.adj = {k: {} for k in self.nodes}
        for e in data.get("edges") or []:
            if len(e) < 2:
                raise RouteError("Qirra noto'g'ri: %r" % (e,))
            a, b = str(e[0]), str(e[1])
            if a not in self.nodes or b not in self.nodes:
                raise RouteError("Qirra noma'lum tugunga ishora qiladi: %s - %s" % (a, b))
            length = float(e[2]) if len(e) > 2 else self._dist(a, b)
            self.adj[a][b] = length
            self.adj[b][a] = length
        self.by_tag = {}
        for n in self.nodes.values():
            if n["tag"] is not None:
                self.by_tag[int(n["tag"])] = n["id"]

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as f:
            return cls(json.load(f))

    def _dist(self, a, b):
        na, nb = self.nodes[a], self.nodes[b]
        return math.hypot(nb["x"] - na["x"], nb["y"] - na["y"])

    def heading(self, a, b):
        """a dan b ga yo'nalish, daraja (0 = +x, 90 = +y)."""
        na, nb = self.nodes[a], self.nodes[b]
        return math.degrees(math.atan2(nb["y"] - na["y"], nb["x"] - na["x"]))

    def turn(self, prev, cur, nxt):
        """prev -> cur yo'lidan kelib, cur da nxt tomonga burilish: 'L', 'R', 'S' yoki 'B'."""
        d = (self.heading(cur, nxt) - self.heading(prev, cur) + 180.0) % 360.0 - 180.0
        if abs(d) <= 45.0:
            return "S"
        if abs(d) >= 135.0:
            return "B"
        return "L" if d > 0 else "R"

    def shortest(self, start, goal, avoid_first=None):
        """Dijkstra. avoid_first: start dan chiqishda shu qo'shniga bormaslik (orqaga qaytmaslik)."""
        if start not in self.nodes or goal not in self.nodes:
            raise RouteError("Noma'lum tugun: %s yoki %s" % (start, goal))
        best = {start: 0.0}
        prev = {}
        pq = [(0.0, start)]
        while pq:
            d, u = heapq.heappop(pq)
            if u == goal:
                break
            if d > best.get(u, math.inf):
                continue
            for v, w in self.adj[u].items():
                if u == start and v == avoid_first:
                    continue
                nd = d + w
                if nd < best.get(v, math.inf):
                    best[v] = nd
                    prev[v] = u
                    heapq.heappush(pq, (nd, v))
        if goal not in best:
            raise RouteError("%s dan %s ga yo'l yo'q" % (start, goal))
        path = [goal]
        while path[-1] != start:
            path.append(prev[path[-1]])
        return path[::-1], best[goal]

    def plan(self, start, facing, goal):
        """Robot start tugunida, facing qo'shnisiga qarab turibdi.

        Qaytaradi: (yo'l, burilishlar). burilishlar[i] - yo'lning (i+1)-tuguniga yetganda
        bajariladigan buyruq; oxirgi tugunda 'STOP'. Robot dastlab facing tomonga yuradi.
        """
        if facing not in self.adj.get(start, {}):
            raise RouteError("%s va %s qo'shni emas" % (start, facing))
        if start == goal:
            raise RouteError("Robot allaqachon manzilda")
        if facing == goal:
            path = [start, goal]
        else:
            try:
                rest, _ = self.shortest(facing, goal, avoid_first=start)
            except RouteError:
                rest, _ = self.shortest(facing, goal)     # boshi berk ko'cha: facing da orqaga ('B')
            path = [start] + rest
        turns = [self.turn(path[i - 1], path[i], path[i + 1]) for i in range(1, len(path) - 1)]
        turns.append("STOP")
        return path, turns

    def as_dict(self):
        edges = []
        for a, nbrs in self.adj.items():
            for b, w in nbrs.items():
                if a < b:
                    edges.append([a, b, round(w, 2)])
        return {"nodes": self.nodes, "edges": edges}

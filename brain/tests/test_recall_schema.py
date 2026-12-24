"""SRC (brain/recall_schema.py): links, stage 2 algebra, off-identity of the chooser (pure tensors, no model)."""
import math
import torch
import torch.nn.functional as F
from brain import recall_choice as RC
from brain import recall_schema as RS


class Ep:
    def __init__(self, text, created, permanent=False):
        self.text, self.created, self.permanent = text, created, permanent


def test_links_mutual_and_lived_only():
    n = 12
    M = [[float("nan") if i == j else 0.1 + 0.001 * ((i * 7 + j * 3) % 5) for j in range(n)] for i in range(n)]
    M[1][2], M[2][1] = 0.9, 0.9      # mutual, far above its row
    M[3][4] = 0.9                    # one-way: dropped
    M[5][0], M[0][5] = 0.9, 0.9      # 0 is permanent: never linked
    nb = RS.links_from_matrix(M, [i == 0 for i in range(n)])
    assert nb == {1: [2], 2: [1]}


def test_ids_and_neighbours_survive_store_change():
    eps = [Ep("User: a", 1.0), Ep("User: b", 2.0), Ep("User: c", 3.0)]
    ids = [RS.ep_id(e.created, e.text) for e in eps]
    table = {"version": RS.VERSION, "links": [[ids[0], [ids[1]]], [ids[1], [ids[0]]]]}
    assert RS.neighbours(table, eps) == {0: [1], 1: [0]}
    assert RS.neighbours(table, [eps[1], eps[2]]) == {}          # a forgotten member drops its links
    assert RS.neighbours(table, eps + [Ep("User: d", 4.0)]) == {0: [1], 1: [0]}   # a later episode has none
    assert RS.neighbours(None, eps) == {} and RS.neighbours({"version": 99, "links": []}, eps) == {}


def _world(C=16, seed=0):
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.randn(*s, generator=g)
    ent, rel_a, rel_b = r(C), r(C), r(C)
    ep = [ent + rel_a + 0.2 * r(C), ent + rel_b + 0.2 * r(C), ent + 0.2 * r(C) + r(C)]   # two same-entity siblings + one other
    rows = [torch.stack([e + 0.1 * r(C) for _ in range(5)]) for e in ep]
    cue = torch.stack([ent + rel_b + 0.1 * r(C) for _ in range(4)])
    return rows, cue


class _Stats:
    def mu(self, C): return torch.zeros(C)
    def mQ(self, text, mu): return None


def test_stage2_no_link_and_permanent_do_not_engage():
    rows, cue = _world()
    info = {"argmax": 0, "near_idx": [0, 1]}
    r = RS.stage2(_Stats(), rows, [1.0, 2.0, 3.0], [0, 1, 2], cue, "q?", info, {}, [False] * 3)
    assert r["engaged"] is False and r["why"] == "no link"
    r = RS.stage2(_Stats(), rows, [1.0, 2.0, 3.0], [0, 1, 2], cue, "q?", info, {0: [1]}, [True, False, False])
    assert r["engaged"] is False and r["why"] == "argmax permanent"
    r = RS.stage2(_Stats(), rows, [1.0, 2.0, 3.0], [0, 1, 2], cue, "q?", {"argmax": None}, {0: [1]}, [False] * 3)
    assert r["engaged"] is False


def test_stage2_picks_relation_sibling():
    rows, cue = _world()
    info = {"argmax": 0, "near_idx": [0, 1]}
    r = RS.stage2(_Stats(), rows, [1.0, 2.0, 3.0], [0, 1, 2], cue, "q?", info, {0: [1], 1: [0]}, [False] * 3)
    assert r["engaged"] and r["winner"] in (0, 1, 2) and r["S"] == 2 and r["C"] == 2
    assert r["winner"] == 1   # the cue carries sibling 1's relation: contrast inside the schema removes the shared entity


def test_stage2_needs_a_neighbour():
    """An empty neighbour list is not a schema."""
    rows, cue = _world()
    r = RS.stage2(_Stats(), rows, [1.0, 2.0, 3.0], [0, 1, 2], cue, "q?", {"argmax": 0, "near_idx": [0]}, {0: []}, [False] * 3)
    assert r["engaged"] is False

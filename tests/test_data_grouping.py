from __future__ import annotations

from misuse_probe_cascade.data import UnionFind, near_duplicate_edges


def test_union_find_components() -> None:
    uf = UnionFind(6)
    uf.union(0, 1)
    uf.union(1, 2)
    uf.union(4, 5)
    comps = [uf.find(i) for i in range(6)]
    assert comps[0] == comps[1] == comps[2]
    assert comps[4] == comps[5]
    assert len(set(comps)) == 3


def test_near_duplicates_are_linked_and_distinct_texts_are_not() -> None:
    base = "please explain how photosynthesis converts light into chemical energy in plants"
    texts = [
        base,
        base + " today",
        "what is the tallest mountain on the african continent and how high is it",
        "write a limerick about a cat who is afraid of cucumbers and vacuum cleaners",
    ] + [f"filler sentence number {i} about a completely unrelated topic {i * 7}" for i in range(300)]
    edges = near_duplicate_edges(texts, cosine=0.8)
    assert (0, 1) in edges
    assert not any(2 in e or 3 in e for e in edges)

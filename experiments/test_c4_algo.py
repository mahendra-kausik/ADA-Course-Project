# test_c4_algo.py
import networkx as nx
from pgmpy.models import DiscreteBayesianNetwork
from _c4_algo import C4, C4_on_target
from typing import Set, Any

# --- brute force LSCA-closure (reference) ---
def brute_force_closure(G: nx.DiGraph, U: Set[Any]) -> Set[Any]:
    """
    Compute L_infty(U) by iteratively adding lowest strict common ancestors (LSCA)
    of pairs in the current set until fixed point.
    """
    def ancestors(node):
        return set(nx.ancestors(G, node)) | {node}

    def lowest_common_ancestors(a, b):
        # common ancestors (including themselves)
        ca = ancestors(a) & ancestors(b)
        # keep those that are minimal: no descendant in ca except itself
        lcas = set()
        for v in ca:
            # check if there's a proper descendant of v that is also in ca
            descendants = set(nx.descendants(G, v))
            if not any((d in ca) for d in descendants):
                lcas.add(v)
        return lcas

    S = set(U)
    while True:
        to_add = set()
        S_list = list(S)
        for i in range(len(S_list)):
            for j in range(i + 1, len(S_list)):
                a = S_list[i]
                b = S_list[j]
                lcas = lowest_common_ancestors(a, b)
                # strict common ancestors: exclude a or b themselves if they are the LCA and equal
                # but here we want LSCA of the pair; the above function returns minimal common ancestors
                to_add.update(lcas)
        newS = S | to_add
        if newS == S:
            break
        S = newS
    return S

# --- helper to convert edges into DiGraph quickly ---
def make_digraph(edges):
    G = nx.DiGraph()
    G.add_edges_from(edges)
    assert nx.is_directed_acyclic_graph(G), "Graph must be DAG for C4"
    return G

# --- TEST CASES ---
def test_simple_lsca():
    # X1 -> A1, X1 -> A2, A1 -> Y, A2 -> Y
    edges = [('X1', 'A1'), ('X1', 'A2'), ('A1', 'Y'), ('A2', 'Y')]
    G = make_digraph(edges)
    U = {'A1', 'A2'}
    expected = brute_force_closure(G, U)
    got = C4(G, set(U))
    assert got == expected
    assert 'X1' in got and 'A1' in got and 'A2' in got

def test_chain_no_new_nodes():
    # A -> B -> Y
    edges = [('A', 'B'), ('B', 'Y')]
    G = make_digraph(edges)
    U = {'B'}
    expected = brute_force_closure(G, U)
    got = C4(G, set(U))
    assert got == expected
    assert got == {'B'}

def test_disjoint_parents():
    # P1 -> Y, P2 -> Y (no common ancestor)
    edges = [('P1', 'Y'), ('P2', 'Y')]
    G = make_digraph(edges)
    U = {'P1', 'P2'}
    expected = brute_force_closure(G, U)
    got = C4(G, set(U))
    assert got == expected
    assert got == {'P1', 'P2'}

def test_empty_U():
    edges = [('A', 'B'), ('B', 'Y')]
    G = make_digraph(edges)
    U = set()
    expected = brute_force_closure(G, U)
    got = C4(G, set(U))
    assert got == expected
    assert got == set()

def test_with_pgmpy_bn_and_C4_on_target():
    # small BN: X -> A1, X -> A2, A1 -> Y, A2 -> Y
    edges = [('X', 'A1'), ('X', 'A2'), ('A1', 'Y'), ('A2', 'Y')]
    bn = DiscreteBayesianNetwork(edges)
    mGISS = C4_on_target(bn, 'Y')
    # parents of Y are A1,A2
    assert 'A1' in mGISS and 'A2' in mGISS and 'X' in mGISS

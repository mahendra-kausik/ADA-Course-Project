import networkx as nx
from pgmpy.models import DiscreteBayesianNetwork
from _c4_algo import C4_on_target

# 1️⃣ Define a simple Bayesian Network graph
# Structure: X -> A1, X -> A2, A1 -> Y, A2 -> Y
edges = [('X', 'A1'), ('X', 'A2'), ('A1', 'Y'), ('A2', 'Y')]
bn = DiscreteBayesianNetwork(edges)

# 2️⃣ Choose the target node (Y)
target = 'Y'

# 3️⃣ Run C4_on_target
mGISS = C4_on_target(bn, target)

print("Parents of Y:", list(bn.predecessors(target)))
print("Minimal Search Space (mGISS):", mGISS)

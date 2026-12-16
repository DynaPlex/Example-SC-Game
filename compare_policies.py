"""How much demand does a policy lose per game? The simple rule and a policy
that picks a random valid action, over 100 000 games. Lower is better.

    .venv/bin/python compare_policies.py
"""
import dynaplex as dp

from mdp import SupplyChainGameMDP
from policies import SimpleRule

mdp = SupplyChainGameMDP()
comparer = dp.PolicyComparer(mdp, number_of_trajectories=100_000, seed=1)
print(comparer.compare({"simple rule": SimpleRule(mdp),
                        "random": dp.RandomPolicy(mdp)}))

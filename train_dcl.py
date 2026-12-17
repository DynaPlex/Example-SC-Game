"""Train a neural network for the game with Deep Controlled Learning, and
compare it with the simple rule.

One network takes the three kinds of decisions: 17 inputs, 107 outputs. Every
generation starts from the policy of the one before; the first starts from the
simple rule.

Runs are idempotent: samples and agents are stored under dynaplex_runs/, and
running the script again loads what is there.

    .venv/bin/python train_dcl.py
"""
import dynaplex as dp

from featurizer import GameFeaturizer
from mdp import SupplyChainGameMDP
from policies import SimpleRule

mdp = SupplyChainGameMDP()
rule = SimpleRule(mdp)

# per generation: 20 000 labelled states, 1000 games per action
dcl = dp.DCL(mdp, rule, n=20_000, m=1000, seed=0)
agents = dcl.run(2, features=GameFeaturizer, network=dp.MLP(hidden=[128, 128]))

comparer = dp.PolicyComparer(mdp, number_of_trajectories=100_000, seed=1)
print(comparer.compare({"simple rule": rule,
                        "random": dp.RandomPolicy(mdp),
                        "agent_gen1": agents[0],
                        "agent_gen2": agents[1]}))

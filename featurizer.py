"""What the neural network sees: the same 17 numbers in each of the three
steps of a round.

One network takes all three kinds of decisions. It therefore always gets the
same input, also when a number has no meaning yet: the places of `plan` are 0
until they are decided. The network also always has 107 outputs, one per
action. DynaPlex only looks at the outputs of the actions that are valid, so at
the first 51 when an order has to be placed, at the next 49 for assembly, and
at the last 7 for transshipment. Every step has its own outputs, so the network
does not need to be told which step is next.
"""
from dataclasses import dataclass
from typing import Final

from dynaplex import Featurizer, GlobalStateWriter, featurizer

from mdp import State, SupplyChainGameMDP


@featurizer
@dataclass(slots=True)
class GameFeaturizer(Featurizer):
    mdp: Final[SupplyChainGameMDP]
    v: Final[GlobalStateWriter]

    def write_features(self, state: State) -> None:
        self.v.append(float(state.rounds_left))
        for place in range(9):
            self.v.append(float(state.stock[place]))
        # plan[7], the shipment, is the last decision: always 0 when one is needed
        for place in range(7):
            self.v.append(float(state.plan[place]))

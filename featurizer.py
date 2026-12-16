"""What the neural network sees: the same 20 numbers in each of the three
steps of a round.

One network takes all three kinds of decisions. It therefore always gets the
same input, also when a number has no meaning yet: what was ordered is 0 until
the order has been placed, and so on. Three of the numbers say which step comes
next. The network also always has 107 outputs, one per action. DynaPlex only
looks at the outputs of the actions that are valid, so at the first 51 when an
order has to be placed, at the next 49 for assembly, and at the last 7 for
transshipment.
"""
from dataclasses import dataclass
from typing import Final

from dynaplex import Featurizer, GlobalStateWriter, featurizer

from mdp import ORDER, State, SupplyChainGameMDP


@featurizer
@dataclass(slots=True)
class GameFeaturizer(Featurizer):
    mdp: Final[SupplyChainGameMDP]
    v: Final[GlobalStateWriter]

    def write_features(self, state: State) -> None:
        self.v.append(float(state.rounds_left))
        # which step is next
        for step in range(3):
            if state.step == step:
                self.v.append(1.0)
            else:
                self.v.append(0.0)
        # in stock
        self.v.append(float(state.phone_cases))
        self.v.append(float(state.electronics))
        self.v.append(float(state.computer_cases))
        self.v.append(float(state.phones_nl))
        self.v.append(float(state.phones_de))
        self.v.append(float(state.computers_nl))
        # on its way
        self.v.append(float(state.electronics_in_transit))
        self.v.append(float(state.phones_in_assembly))
        self.v.append(float(state.computers_in_assembly))
        # decided this round: the order ...
        for item in range(5):
            if state.step == ORDER:
                self.v.append(0.0)
            else:
                self.v.append(float(self.mdp.orders[state.order, item]))
        # ... and the assembly
        self.v.append(float(state.new_phones))
        self.v.append(float(state.new_computers))

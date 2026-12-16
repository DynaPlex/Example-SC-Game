"""The supply chain game, as a Markov decision process.

A player runs a small supply chain for ten rounds. Two products, smartphones
and game computers, are assembled from a case and an electronics module; the
electronics module is the same for both. There are three markets: smartphones
in Germany, smartphones in the Netherlands, game computers in the Netherlands.

Every round:

  1. Decisions, in three steps.
       * External orders, for at most 6 cost units: a component costs 1, a
         ready-made product costs 3.
       * Assembly: a product takes one case and one electronics module.
       * Transshipment: smartphones from the Netherlands to Germany.
  2. Event. Everything that is on its way moves one place further:
       * ordered cases and ready-made products arrive in stock,
       * ordered electronics modules go in transit, and arrive one round later,
       * products of which the assembly starts arrive one round later.
     Then there is demand in ONE market, drawn uniformly from the three, for 1
     to 6 products, drawn uniformly. Demand that cannot be met is lost.

The objective is to lose as little demand as possible. Stock costs nothing,
and what is left after the last round is worth nothing.

One decision of the player is a combination of the three steps: 51 orders x 49
assembly plans x 7 shipments = 17 493 actions. This model does not have those
actions. It takes the three steps as three actions in a row, so that there are
51 + 49 + 7 = 107 actions, of which at most 51 are valid at the same time. The
state in between has to say which step comes next (`step`), and what was
decided in the earlier steps of this round.
"""
from dataclasses import dataclass

import numpy as np

from dynaplex import mdp
from dynaplex.modelling import (
    ConstArray2D,
    HorizonType,
    StateCategory,
    TrajectoryContext,
    Validity,
    const_dataclass,
)

# the three steps of a round
ORDER = 0
ASSEMBLE = 1
SHIP = 2

# the columns of `SupplyChainGameMDP.orders`
PHONE_CASE = 0
ELECTRONICS = 1
COMPUTER_CASE = 2
PHONE = 3
COMPUTER = 4


@dataclass(slots=True)
class State:
    rounds_left: int             # including the current round
    step: int                    # which decision is next: ORDER, ASSEMBLE or SHIP
    # in stock
    phone_cases: int
    electronics: int
    computer_cases: int
    phones_nl: int
    phones_de: int
    computers_nl: int
    # on its way since an earlier round: in stock after the next event
    electronics_in_transit: int
    phones_in_assembly: int
    computers_in_assembly: int
    # decided in an earlier step of this round
    order: int                   # row of `mdp.orders`; has a meaning after step ORDER
    new_phones: int              # assembly starts this round
    new_computers: int
    category: StateCategory      # AWAIT_ACTION, AWAIT_EVENT or FINAL


@mdp
@const_dataclass(init=False, slots=True)
class SupplyChainGameMDP:
    """See the module docstring. The actions are numbered

        0 ... 50      external order: the row of `orders`
        51 ... 99     assembly: 51 + phones + 7 * computers
        100 ... 106   transshipment: 100 + phones

    and `write_action_validity` only allows the actions of the current step.
    """

    n_rounds: int
    max_quantity: int                # most one can assemble or ship per round
    max_demand: int
    orders: ConstArray2D[np.int64]   # all ways to spend 6: [n_orders, 5] quantities
    n_orders: int
    first_assembly: int              # number of the first assembly action
    first_ship: int                  # number of the first transshipment action
    num_actions: int
    horizon_type: HorizonType

    def __init__(self, n_rounds: int = 10):
        budget = 6
        self.n_rounds = n_rounds
        self.max_quantity = 6
        self.max_demand = 6
        # Stock costs nothing, so the whole budget is always spent.
        self.orders = np.array(
            [(phone_case, electronics, computer_case, phone, computer)
             for phone_case in range(budget + 1)
             for electronics in range(budget + 1)
             for computer_case in range(budget + 1)
             for phone in range(budget // 3 + 1)
             for computer in range(budget // 3 + 1)
             if phone_case + electronics + computer_case + 3 * (phone + computer) == budget],
            dtype=np.int64)
        self.n_orders = len(self.orders)                                # 51
        self.first_assembly = self.n_orders
        self.first_ship = self.first_assembly + (self.max_quantity + 1) ** 2
        self.num_actions = self.first_ship + self.max_quantity + 1      # 107
        self.horizon_type = HorizonType.FINITE

    def get_initial_state(self, context: TrajectoryContext) -> State:
        return State(rounds_left=self.n_rounds, step=ORDER,
                     phone_cases=2, electronics=2, computer_cases=2,
                     phones_nl=3, phones_de=0, computers_nl=0,
                     electronics_in_transit=2, phones_in_assembly=3, computers_in_assembly=3,
                     order=0, new_phones=0, new_computers=0,
                     category=StateCategory.AWAIT_ACTION)

    def write_action_validity(self, state: State, valid: Validity) -> None:
        for action in range(self.num_actions):
            valid.set(action, False)
        if state.step == ORDER:
            for action in range(self.n_orders):
                valid.set(action, True)
        elif state.step == ASSEMBLE:
            for computers in range(self.max_quantity + 1):
                for phones in range(self.max_quantity + 1):
                    action = self.first_assembly + phones + 7 * computers
                    valid.set(action, phones <= state.phone_cases
                                      and computers <= state.computer_cases
                                      and phones + computers <= state.electronics)
        else:
            for phones in range(self.max_quantity + 1):
                valid.set(self.first_ship + phones, phones <= state.phones_nl)

    def modify_state_with_action(self, state: State, context: TrajectoryContext,
                                 action: int) -> None:
        if state.step == ORDER:
            state.order = action                    # arrives in the event
            state.step = ASSEMBLE
        elif state.step == ASSEMBLE:
            plan = action - self.first_assembly
            state.new_phones = plan % 7
            state.new_computers = plan // 7
            state.phone_cases -= state.new_phones
            state.computer_cases -= state.new_computers
            state.electronics -= state.new_phones + state.new_computers
            state.step = SHIP
        else:
            phones = action - self.first_ship
            state.phones_nl -= phones
            state.phones_de += phones
            state.category = StateCategory.AWAIT_EVENT   # the round is planned

    def modify_state_with_event(self, state: State, context: TrajectoryContext) -> None:
        # 1. everything that is on its way moves one place further
        state.electronics += state.electronics_in_transit
        state.phones_nl += state.phones_in_assembly
        state.computers_nl += state.computers_in_assembly
        state.phones_in_assembly = state.new_phones
        state.computers_in_assembly = state.new_computers
        state.phone_cases += int(self.orders[state.order, PHONE_CASE])
        state.electronics_in_transit = int(self.orders[state.order, ELECTRONICS])
        state.computer_cases += int(self.orders[state.order, COMPUTER_CASE])
        state.phones_nl += int(self.orders[state.order, PHONE])
        state.computers_nl += int(self.orders[state.order, COMPUTER])
        # 2. demand in one of the three markets
        market = context.rng.choice(3)
        demand = 1 + context.rng.choice(self.max_demand)
        sold = 0
        if market == 0:
            sold = min(demand, state.phones_de)
            state.phones_de -= sold
        elif market == 1:
            sold = min(demand, state.phones_nl)
            state.phones_nl -= sold
        else:
            sold = min(demand, state.computers_nl)
            state.computers_nl -= sold
        context.cumulative_cost += demand - sold         # lost demand
        # 3. the next round
        context.time_elapsed += 1
        state.rounds_left -= 1
        state.step = ORDER
        state.order = 0
        state.new_phones = 0
        state.new_computers = 0
        if state.rounds_left == 0:
            state.category = StateCategory.FINAL
        else:
            state.category = StateCategory.AWAIT_ACTION

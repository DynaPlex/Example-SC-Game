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
decided in the earlier steps of this round (`plan`).

The state follows the board of the game. The board has nine places where
things are (`stock`) and eight places where the player writes a decision
(`plan`):

    stock[0]  electronics modules in transit       plan[0]  order phone cases
    stock[1]  phone cases                          plan[1]  order electronics modules
    stock[2]  electronics modules                  plan[2]  order computer cases
    stock[3]  computer cases                       plan[3]  order ready-made phones
    stock[4]  phones in assembly                   plan[4]  order ready-made computers
    stock[5]  computers in assembly                plan[5]  assemble phones
    stock[6]  phones in Germany                    plan[6]  assemble computers
    stock[7]  phones in the Netherlands            plan[7]  ship phones to Germany
    stock[8]  computers in the Netherlands

The last three places of `stock` are the three markets.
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


@dataclass(slots=True)
class State:
    rounds_left: int             # including the current round
    step: int                    # which decision is next: ORDER, ASSEMBLE or SHIP
    stock: list[int]             # what is where: 9 places, see the module docstring
    plan: list[int]              # what is decided this round: 8 places, 0 until decided
    category: StateCategory      # AWAIT_ACTION, AWAIT_EVENT or FINAL


@mdp
@const_dataclass(init=False, slots=True)
class SupplyChainGameMDP:
    """See the module docstring. The actions are numbered

        0 ... 50      external order: the row of `orders`
        51 ... 99     assembly: 51 + phones + 7 * computers
        100 ... 106   shipment: 100 + phones

    and `write_action_validity` only allows the actions of the current step.
    """

    n_rounds: int
    max_quantity: int                # most one can assemble or ship per round
    max_demand: int
    orders: ConstArray2D[np.int64]   # all ways to spend 6: [n_orders, 5], a row is plan[0:5]
    n_orders: int
    first_assembly: int              # number of the first assembly action
    first_ship: int                  # number of the first shipment action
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
                     stock=[2, 2, 2, 2, 3, 3, 0, 3, 0],
                     plan=[0, 0, 0, 0, 0, 0, 0, 0],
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
                    valid.set(action, phones <= state.stock[1]
                                      and computers <= state.stock[3]
                                      and phones + computers <= state.stock[2])
        else:
            for phones in range(self.max_quantity + 1):
                valid.set(self.first_ship + phones, phones <= state.stock[7])

    def modify_state_with_action(self, state: State, context: TrajectoryContext,
                                 action: int) -> None:
        stock = state.stock
        plan = state.plan
        if state.step == ORDER:
            for i in range(5):
                plan[i] = int(self.orders[action, i])
            state.step = ASSEMBLE
        elif state.step == ASSEMBLE:
            combination = action - self.first_assembly   # 0 ... 48
            plan[5] = combination % 7                    # phones
            plan[6] = combination // 7                   # computers
            stock[1] -= plan[5]                          # a phone case each
            stock[2] -= plan[5] + plan[6]                # an electronics module each
            stock[3] -= plan[6]                          # a computer case each
            state.step = SHIP
        else:
            plan[7] = action - self.first_ship           # 0 ... 6
            stock[7] -= plan[7]                          # leaves the Netherlands
            state.category = StateCategory.AWAIT_EVENT   # the round is planned

    def modify_state_with_event(self, state: State, context: TrajectoryContext) -> None:
        stock = state.stock
        plan = state.plan
        # 1. what was in transit or in assembly arrives
        stock[2] += stock[0]         # electronics modules
        stock[7] += stock[4]         # phones
        stock[8] += stock[5]         # computers
        # 2. what was decided this round moves one place further
        stock[1] += plan[0]          # phone cases
        stock[0] = plan[1]           # electronics modules, now in transit
        stock[3] += plan[2]          # computer cases
        stock[7] += plan[3]          # ready-made phones
        stock[8] += plan[4]          # ready-made computers
        stock[4] = plan[5]           # phones, now in assembly
        stock[5] = plan[6]           # computers, now in assembly
        stock[6] += plan[7]          # phones shipped to Germany
        for i in range(8):
            plan[i] = 0
        # 3. demand in one of the three markets
        market = 6 + context.rng.choice(3)
        demand = 1 + context.rng.choice(self.max_demand)
        sold = min(demand, stock[market])
        stock[market] -= sold
        context.cumulative_cost += demand - sold         # lost demand
        # 4. the next round
        context.time_elapsed += 1
        state.rounds_left -= 1
        state.step = ORDER
        if state.rounds_left == 0:
            state.category = StateCategory.FINAL
        else:
            state.category = StateCategory.AWAIT_ACTION

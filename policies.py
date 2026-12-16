"""A simple rule for the game, as a benchmark.

  * Orders. As long as components can still become products in time, order
    components: six times one component, each time what is scarcest. In the last
    three rounds an electronics module comes too late, so buy two ready-made
    products, each time the product that is scarcest.
  * Assembly. Assemble what is possible, one by one, each time the product
    that is scarcest.
  * Transshipment. Divide the smartphones evenly over the two countries.

Smartphones have two markets and game computers one, so a game computer is
scarcer than a smartphone when there are fewer than half as many of them.
"""
from dynaplex import policy
from dynaplex.modelling import const_dataclass

from mdp import ASSEMBLE, ORDER, State, SupplyChainGameMDP


@policy
@const_dataclass(slots=True)
class SimpleRule:
    """See the module docstring."""

    mdp: SupplyChainGameMDP

    def _find_order(self, phone_cases: int, electronics: int, computer_cases: int,
                    phones: int, computers: int) -> int:
        """The action that places this order."""
        orders = self.mdp.orders
        for row in range(self.mdp.n_orders):
            if (orders[row, 0] == phone_cases and orders[row, 1] == electronics
                    and orders[row, 2] == computer_cases and orders[row, 3] == phones
                    and orders[row, 4] == computers):
                return row
        return 0

    def get_action(self, state: State) -> int:
        # finished products, in stock or in assembly
        phones = (state.phones_nl + state.phones_de
                  + state.phones_in_assembly + state.new_phones)
        computers = (state.computers_nl
                     + state.computers_in_assembly + state.new_computers)

        if state.step == ORDER:
            if state.rounds_left <= 3:
                buy_phones = 0
                buy_computers = 0
                for _i in range(2):
                    if 2 * (computers + buy_computers) < phones + buy_phones:
                        buy_computers += 1
                    else:
                        buy_phones += 1
                return self._find_order(0, 0, 0, buy_phones, buy_computers)
            phone_cases = 0
            electronics = 0
            computer_cases = 0
            for _i in range(6):
                all_phone_cases = state.phone_cases + phone_cases
                all_computer_cases = state.computer_cases + computer_cases
                all_electronics = (state.electronics + state.electronics_in_transit
                                   + electronics)
                if all_electronics < all_phone_cases + all_computer_cases:
                    electronics += 1
                elif 2 * (computers + all_computer_cases) < phones + all_phone_cases:
                    computer_cases += 1
                else:
                    phone_cases += 1
            return self._find_order(phone_cases, electronics, computer_cases, 0, 0)

        if state.step == ASSEMBLE:
            new_phones = 0
            new_computers = 0
            while new_phones + new_computers < state.electronics:
                can_phone = new_phones < min(state.phone_cases, self.mdp.max_quantity)
                can_computer = new_computers < min(state.computer_cases, self.mdp.max_quantity)
                if not can_phone and not can_computer:
                    break
                want_computer = 2 * (computers + new_computers) < phones + new_phones
                if can_computer and (want_computer or not can_phone):
                    new_computers += 1
                else:
                    new_phones += 1
            return self.mdp.first_assembly + new_phones + 7 * new_computers

        # transshipment: what arrives in the Netherlands this round counts as well
        arriving = state.phones_in_assembly + int(self.mdp.orders[state.order, 3])
        surplus = state.phones_nl + arriving - state.phones_de
        ship = max(0, surplus // 2)
        ship = min(ship, min(state.phones_nl, self.mdp.max_quantity))
        return self.mdp.first_ship + ship

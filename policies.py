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
        stock = state.stock
        plan = state.plan
        # finished products, in stock or in assembly
        phones = stock[6] + stock[7] + stock[4] + plan[5]
        computers = stock[8] + stock[5] + plan[6]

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
                all_phone_cases = stock[1] + phone_cases
                all_computer_cases = stock[3] + computer_cases
                all_electronics = stock[2] + stock[0] + electronics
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
            while new_phones + new_computers < stock[2]:
                can_phone = new_phones < min(stock[1], self.mdp.max_quantity)
                can_computer = new_computers < min(stock[3], self.mdp.max_quantity)
                if not can_phone and not can_computer:
                    break
                want_computer = 2 * (computers + new_computers) < phones + new_phones
                if can_computer and (want_computer or not can_phone):
                    new_computers += 1
                else:
                    new_phones += 1
            return self.mdp.first_assembly + new_phones + 7 * new_computers

        # transshipment: what arrives in the Netherlands this round counts as well
        arriving = stock[4] + plan[3]
        surplus = stock[7] + arriving - stock[6]
        ship = max(0, surplus // 2)
        ship = min(ship, min(stock[7], self.mdp.max_quantity))
        return self.mdp.first_ship + ship

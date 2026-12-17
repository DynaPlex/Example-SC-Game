# Example-SC-Game

A [DynaPlex](https://dynaplex.github.io/DynaPlex/) example about **decisions
that consist of several parts**: a small supply chain in which the player, in
every round, places orders, assembles products and ships them. All
combinations together are 17 493 actions. The example shows how the same game
is modelled with 107 actions, so that one ordinary neural network can play it.

The game was made for a workshop on deep reinforcement learning in logistics
of the European Supply Chain Forum (ESCF), Eindhoven, January 2020.

## The game

The player sells two products in three markets: smartphones in Germany,
smartphones in the Netherlands, and game computers in the Netherlands. A
product is assembled from a case and an electronics module. The electronics
module is the same for both products.

A game takes ten rounds. Every round the player

1. **orders**, for at most 6 cost units. A component costs 1, a ready-made
   product costs 3;
2. **assembles** products from the components in stock;
3. **ships** smartphones from the Netherlands to Germany.

Then everything moves one place further:

| what | in stock |
|---|---|
| ordered cases, ready-made products, shipped smartphones | this round |
| ordered electronics modules, products from assembly | next round |

Finally there is demand in one of the three markets, for 1 to 6 products. The
market and the number are random, and all outcomes are equally likely. Demand
that cannot be met is lost. The goal is to lose as little as possible. On
average, 35 products are asked for in a game.

## Install and run

Run the commands from the root of the repository, with Python 3.11 to 3.14.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Then compare the simple rule with random play, which takes a few seconds:

```bash
.venv/bin/python compare_policies.py
```

## One decision, three actions

The model is in [`mdp.py`](mdp.py). A round has 51 possible orders (the ways to
spend 6), 49 assembly plans (0 to 6 of each product) and 7 shipments (0 to 6).

**One action per round** would be a combination of the three:
51 × 49 × 7 = 17 493 actions. A neural network policy has one output per
action, and Deep Controlled Learning has to try the actions to find the good
one. That does not scale.

**Three actions per round** is what the model does. The player first orders,
then assembles, then ships: 51 + 49 + 7 = 107 actions, and never more than 51
to choose from. Nothing is lost by this: every combination can still be
played.

The price is a larger state. The state in between has to say which step comes
next, and what was decided in the earlier steps of the round:

```python
@dataclass(slots=True)
class State:
    rounds_left: int             # including the current round
    step: int                    # which decision is next: ORDER, ASSEMBLE or SHIP
    stock: list[int]             # what is where: 9 places, see the module docstring
    plan: list[int]              # what is decided this round: 8 places, 0 until decided
    category: StateCategory      # AWAIT_ACTION, AWAIT_EVENT or FINAL
```

The two lists follow the board of the game. `stock` has the circles (in
transit, in assembly) and the triangles (in stock). `plan` has the green
squares, where the player writes the decisions of the round: the orders (red),
the assembly (orange) and the shipment (blue).

![The board of the game, with the position in the lists for every place](board.png)

An action fills in its part of `plan`. The event moves everything one place
further, and sets `plan` back to 0.

`write_action_validity` allows only the actions of the current step: an order
in step `ORDER`, and so on. In step `ASSEMBLE` it also looks at the components
in stock.

## One network for the three steps

The three steps could have a network each. This example uses one network for
all of them ([`featurizer.py`](featurizer.py)).

- **Input**: always the same 17 numbers: the rounds left, the 9 places of
  `stock`, and the orders and the assembly in `plan`. A number that has no
  meaning yet is 0, such as the quantities ordered when the order still has to
  be placed. The step is not an input: every step has its own outputs.
- **Output**: always 107 numbers, the first 51 for the orders, the next 49 for
  assembly, the last 7 for shipping. DynaPlex only looks at the outputs of the
  valid actions, and picks the highest of those.

## Training a policy

[`policies.py`](policies.py) has a simple rule: order the component that is
scarcest, assemble what is possible, divide the smartphones evenly over the
two countries, and buy ready-made products in the last three rounds.
[`train_dcl.py`](train_dcl.py) improves this rule with Deep Controlled
Learning:

```bash
.venv/bin/python train_dcl.py
```

### Results

Lost demand per game, over 100 000 games, paired on common random numbers
(DynaPlex 2.0.2, 2026-12-17). Lower is better.

| policy | lost demand | standard error |
|---|---:|---:|
| random | 14.89 | 0.02 |
| simple rule | 8.26 | 0.01 |
| network, generation 1 | 7.24 | 0.01 |
| network, generation 2 | 7.04 | 0.01 |

The whole script took 8 minutes on an M4 Pro laptop. Labelling the states for
generation 1 took 19 seconds. For generation 2 it took 6 minutes, because the
games are then played by the network of generation 1 instead of the simple
rule.

## Basis

The rules are those of the board game that Remco Dijkman and Willem van
Jaarsveld made for the workshop. Afterwards the game was modelled in an
earlier, C++ version of DynaPlex. The code in this repository is newly written
for DynaPlex 2.

The game is also the basis of an experiment on how people plan with and
without the support of an AI tool:

> Lijia Tan, Eirini Spiliotopoulou & Willem van Jaarsveld (2025), *Can
> Artificial Intelligence Support Bridge the Experience Gap in Supply Chain
> Planning?*, working paper.

## Licence

MIT, see [`LICENSE`](LICENSE). This does not cover the maps (freevectormaps.com)
and the icons (flaticon.com/authors/prettycons) in `board.png`.

# Evaluation

Everything here is measured on synthetic leagues generated with seeds the demo does not use (`(101, 102, 103)`). Reproduce with
`python -m so.evaluate` (about a minute). The numbers say how well the methods recover what the simulator hid. They are not a claim
about a real sport: the tracking is drawn by the generator to five play signatures, and real possessions do not come labelled.

## 1. Are plays named correctly from tracking?

12 fresh games of tracking (96 possessions each). Segmentation found every possession in 12 of 12 games.

| | this build | always the commonest play |
|---|---|---|
| accuracy (mean over games) | 92.4% | 35.7% |
| worst game | 87.5% | |

Confusions (truth, named), all games:

| truth | named | count |
|---|---|---|
| spot_up | isolation | 46 |
| pick_and_roll | isolation | 42 |

Every mistake is a pick-and-roll where the screener popped out instead of rolling, or a spot-up where the pass came at once, both
of which the generator draws one time in seven. The rules were written for the generator's signatures, so this is a statement
about the generator, not about real video.

## 2. Are the tendencies honest?

For every team, situation and play: the estimated share from the team's first ten games against the hidden probability the generator used.

| | this build (by situation) | ignoring the situation |
|---|---|---|
| mean absolute error of the share | 1.7% | 6.5% |
| hidden share inside the 95% interval | 93.1% | |

## 3. Are the lineup estimates better than raw plus-minus?

Our team's five defensive units, estimated from 15 games and scored against the hidden points-per-possession each really allows
by play. Then the 5 held-out games: points actually scored against us against the prediction from the simulation (opponent
tendencies from their earlier games, our lineup estimates) and from raw plus-minus.

| league | error vs truth, shrunk (per play) | raw (per play) | shrunk, lineup overall |
|---|---|---|---|
| 101 | 0.092 | 0.137 | 0.03 |
| 102 | 0.126 | 0.168 | 0.054 |
| 103 | 0.102 | 0.181 | 0.057 |

Held-out games (15): mean absolute error in points, simulation **8.1**, raw plus-minus **8.1**;
mean actual 101.5 points. A game's score is mostly chance (its standard deviation here is about 10 points), so neither
method can predict it closely; the shrunk estimates are closer to the hidden truth, which is the thing a coach wants to know.

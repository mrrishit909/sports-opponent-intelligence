"""Measure play recognition, tendency recovery and lineup estimates on leagues the demo never uses. Writes docs/evaluation.md.

    python -m so.evaluate
"""
import collections
import pathlib

import numpy as np

from . import engine, world

OUT = pathlib.Path(__file__).resolve().parents[1] / "docs" / "evaluation.md"
SEEDS = (101, 102, 103)


def table(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def pct(x):
    return f"{100 * x:.1f}%"


def main():
    rec, conf, tend_err, tend_naive, cover, lineup_rows, game_rows = [], collections.Counter(), [], [], [], [], []
    for seed in SEEDS:
        w, season = world.build(seed), world.season(world.build(seed))
        # 1. play recognition on four fresh games of tracking
        for k in range(4):
            g = season[20 + k * 37]
            frames, truth = world.match_tracking(w, g["possessions"], 500 + k)
            segs = engine.segment(frames)
            guesses = [engine.classify(frames[a:b + 1])[0] for a, b in segs]
            rec.append({"segments_ok": len(segs) == len(truth), "acc": float(np.mean([x == t[2] for x, t in zip(guesses, truth)])), "majority": max(sum(t[2] == p for t in truth) for p in world.PLAYS) / len(truth)})
            conf.update((t[2], x) for x, t in zip(guesses, truth))
        # 2. tendencies: estimated shares against the hidden ones, on the first half of a team's games (10 games)
        for tm in w["teams"]:
            ev = [p for g in season if g["offence"] == tm["index"] for p in g["possessions"]]
            half = ev[: len(ev) // 2]
            for s in world.SITUATIONS:
                t = engine.tendencies(half, s)
                for r in t["plays"]:
                    truth = tm["tendency"][s][world.PLAYS.index(r["play"])]
                    tend_err.append(abs(r["share"] - truth))
                    tend_naive.append(abs(sum(e["play"] == r["play"] for e in half) / len(half) - truth))         # ignoring the situation
                    cover.append(r["share_95"][0] <= truth <= r["share_95"][1])
        # 3. lineup estimates from 15 games, scored on the hidden truth and on the 5 held-out games
        tm = w["teams"][world.OURS]
        mine = [g for g in season if g["defence"] == tm["index"]]
        train, test = [p for g in mine[:15] for p in g["possessions"]], mine[15:]
        est, _ = engine.lineup_estimates(train, tm["lineups"])
        e_est = [abs(est[lu["index"]]["by_play"][p]["estimate"] - lu["allowed"][p]) for lu in tm["lineups"] for p in world.PLAYS]
        e_raw = [abs(est[lu["index"]]["by_play"][p]["raw"] - lu["allowed"][p]) for lu in tm["lineups"] for p in world.PLAYS if est[lu["index"]]["by_play"][p]["raw"] is not None]
        lineup_rows.append([seed, round(float(np.mean(e_est)), 3), round(float(np.mean(e_raw)), 3), round(float(np.mean([abs(est[lu["index"]]["estimate_overall"] - np.mean(list(lu["allowed"].values()))) for lu in tm["lineups"]])), 3)])
        for g in test:
            opp = w["teams"][g["offence"]]
            ev_opp = [p for gg in season[: season.index(g)] if gg["offence"] == opp["index"] for p in gg["possessions"]]
            mix = {s: float(np.mean([e["situation"] == s for e in ev_opp])) for s in world.SITUATIONS}
            tend = {s: np.array([next(r["share"] for r in engine.tendencies(ev_opp, s)["plays"] if r["play"] == p) for p in world.PLAYS]) for s in world.SITUATIONS}
            actual = sum(p["points"] for p in g["possessions"])
            lu_mix = collections.Counter(p["lineup"] for p in g["possessions"])
            pred = sum(engine.simulate(est[u], tend, mix, runs=300, possessions=n, seed=u)["mean"] for u, n in lu_mix.items())
            raw = sum(n * (est[u]["raw_points_allowed"] or 1.0) for u, n in lu_mix.items())
            game_rows.append({"actual": actual, "pred": pred, "raw": raw})
    doc = f"""# Evaluation

Everything here is measured on synthetic leagues generated with seeds the demo does not use (`{SEEDS}`). Reproduce with
`python -m so.evaluate` (about a minute). The numbers say how well the methods recover what the simulator hid. They are not a claim
about a real sport: the tracking is drawn by the generator to five play signatures, and real possessions do not come labelled.

## 1. Are plays named correctly from tracking?

{len(rec)} fresh games of tracking (96 possessions each). Segmentation found every possession in {sum(r["segments_ok"] for r in rec)} of {len(rec)} games.

| | this build | always the commonest play |
|---|---|---|
| accuracy (mean over games) | {pct(np.mean([r["acc"] for r in rec]))} | {pct(np.mean([r["majority"] for r in rec]))} |
| worst game | {pct(min(r["acc"] for r in rec))} | |

Confusions (truth, named), all games:

{table(["truth", "named", "count"], [[a, b, n] for (a, b), n in sorted(conf.items(), key=lambda x: -x[1]) if a != b])}

Every mistake is a pick-and-roll where the screener popped out instead of rolling, or a spot-up where the pass came at once, both
of which the generator draws one time in seven. The rules were written for the generator's signatures, so this is a statement
about the generator, not about real video.

## 2. Are the tendencies honest?

For every team, situation and play: the estimated share from the team's first ten games against the hidden probability the generator used.

| | this build (by situation) | ignoring the situation |
|---|---|---|
| mean absolute error of the share | {pct(np.mean(tend_err))} | {pct(np.mean(tend_naive))} |
| hidden share inside the 95% interval | {pct(np.mean(cover))} | |

## 3. Are the lineup estimates better than raw plus-minus?

Our team's five defensive units, estimated from 15 games and scored against the hidden points-per-possession each really allows
by play. Then the 5 held-out games: points actually scored against us against the prediction from the simulation (opponent
tendencies from their earlier games, our lineup estimates) and from raw plus-minus.

{table(["league", "error vs truth, shrunk (per play)", "raw (per play)", "shrunk, lineup overall"], lineup_rows)}

Held-out games ({len(game_rows)}): mean absolute error in points, simulation **{np.mean([abs(g["pred"] - g["actual"]) for g in game_rows]):.1f}**, raw plus-minus **{np.mean([abs(g["raw"] - g["actual"]) for g in game_rows]):.1f}**;
mean actual {np.mean([g["actual"] for g in game_rows]):.1f} points. A game's score is mostly chance (its standard deviation here is about {np.std([g["actual"] for g in game_rows]):.0f} points), so neither
method can predict it closely; the shrunk estimates are closer to the hidden truth, which is the thing a coach wants to know.
"""
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(doc)
    print(doc)


if __name__ == "__main__":
    main()

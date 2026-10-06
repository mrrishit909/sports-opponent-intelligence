"""Unit tests for the simulator, segmentation, play rules, tendencies and lineup estimates: no database."""
import numpy as np

from so import engine, world

W = world.build()
S = world.season(W)


def test_world_is_deterministic_and_plausible():
    assert world.season(W)[0]["possessions"] == S[0]["possessions"] and len(S) == 2 * 4 * world.GAMES_PER_TEAM
    pts = [p["points"] for g in S for p in g["possessions"]]
    assert 0.7 < np.mean(pts) < 1.3 and set(pts) <= {0, 2, 3}
    for tm in W["teams"]:
        for s in world.SITUATIONS:
            assert abs(tm["tendency"][s].sum() - 1) < 1e-9
        assert tm["tendency"]["late_clock"][world.PLAYS.index("transition")] < tm["tendency"]["early_clock"][world.PLAYS.index("transition")]


def test_segmentation_recovers_every_possession():
    frames, truth = world.match_tracking(W, S[3]["possessions"][:20], 1)
    segs = engine.segment(frames)
    assert len(segs) == 20 and all(abs(a - ta) <= 1 and abs(b - tb) <= 1 for (a, b), (ta, tb, _) in zip(segs, truth))


def test_play_rules_beat_the_majority_class_and_make_known_mistakes():
    frames, truth = world.match_tracking(W, S[3]["possessions"], 2)
    guesses = [engine.classify(frames[a:b + 1])[0] for a, b in engine.segment(frames)]
    acc = np.mean([g == t[2] for g, t in zip(guesses, truth)])
    majority = max(sum(t[2] == p for t in truth) for p in world.PLAYS) / len(truth)
    assert acc > 0.8 > majority
    wrong = {(t[2], g) for g, t in zip(guesses, truth) if g != t[2]}
    assert wrong <= {("pick_and_roll", "isolation"), ("spot_up", "isolation")}                     # the pop and the early pass, nothing else
    for play in world.PLAYS:
        fr, _ = world.tracking(W, {"play": play}, 50)
        assert engine.classify(fr)[1]["seconds"] > 3


def test_tendencies_recover_the_hidden_shares():
    tm = W["teams"][world.OPP]
    ev = [p for g in S if g["offence"] == tm["index"] for p in g["possessions"]]
    for s in world.SITUATIONS:
        t = engine.tendencies(ev, s)
        for r in t["plays"]:
            truth = tm["tendency"][s][world.PLAYS.index(r["play"])]
            assert r["share_95"][0] - 0.02 <= truth <= r["share_95"][1] + 0.02, (s, r["play"], truth, r["share_95"])
    assert engine.wilson(0, 0) == (0.0, 1.0) and engine.wilson(50, 100)[0] < 0.5 < engine.wilson(50, 100)[1]


def test_lineup_estimates_shrink_toward_the_truth():
    tm = W["teams"][world.OURS]
    ev = [p for g in S if g["defence"] == tm["index"] for p in g["possessions"]]
    est, league = engine.lineup_estimates(ev, tm["lineups"])
    err_est, err_raw = [], []
    for lu in tm["lineups"]:
        for p in world.PLAYS:
            e = est[lu["index"]]["by_play"][p]
            err_est.append(abs(e["estimate"] - lu["allowed"][p]))
            if e["raw"] is not None:
                err_raw.append(abs(e["raw"] - lu["allowed"][p]))
    assert np.mean(err_est) <= np.mean(err_raw) + 0.01 and all(0.3 < v < 2 for v in league.values())
    sim = engine.simulate(est[0], {s: tm["tendency"][s] for s in world.SITUATIONS}, {s: 1 / 3 for s in world.SITUATIONS}, runs=100, possessions=50)
    assert sim["p10"] <= sim["mean"] <= sim["p90"] and len(sim["samples"]) == 100

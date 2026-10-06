"""Possession segmentation and play recognition from tracking, tendency mining with intervals, lineup estimates with
shrinkage, and the Monte Carlo lineup comparison."""
import numpy as np

from . import world

VERSION = "plays-rules-1"
SHRINK_PLAY, SHRINK_LINEUP = 25.0, 40.0        # pseudo-possessions pulling a (lineup, play) estimate toward the lineup, and the lineup toward the league


def segment(frames):
    """Split a tracking record into possessions at dead-ball spells: the ball still, near midcourt, for 15 frames or more.
    -> [(first_frame, last_frame)]"""
    ball = frames[:, 10]
    still = (np.abs(ball[:, 0] - 14.0) < 1.0) & (np.abs(ball[:, 1] - 7.5) < 1.0)
    out, start, run = [], None, 0
    for i, s in enumerate(still):
        run = run + 1 if s else 0
        if not s and start is None:
            start = i
        if run >= 15 and start is not None and i - run + 1 > start:
            out.append((start, i - run))
            start = None
    if start is not None:
        out.append((start, len(frames) - 1))
    return [(a, b) for a, b in out if b - a >= 2 * world.FPS]


def classify(fr):
    """Name the play from the geometry of one possession's tracking. Rules, not a learned model. -> (play, evidence)"""
    off, ball = fr[:, :5], fr[:, 10]
    T = len(fr)
    d_basket = np.linalg.norm(ball - world.BASKET, axis=1)
    d_ball = np.linalg.norm(off - ball[:, None, :], axis=2)
    handler = d_ball.argmin(axis=1)
    ev = {"frames": int(T), "seconds": round(T / world.FPS, 1), "ball_start_x": round(float(ball[0, 0]), 1), "near_basket_share": round(float((d_basket < 3.5).mean()), 2), "shot_distance_m": round(float(d_basket[-1]), 1)}
    if ball[0, 0] < 10 and ball[-1, 0] > 18:
        return "transition", {**ev, "why": "the ball crossed from the back court at speed"}
    if ev["near_basket_share"] > 0.4:
        return "post_up", {**ev, "why": "the ball lived within 3.5 m of the basket"}
    h0 = int(np.bincount(handler[: T // 2]).argmax())
    others = [i for i in range(5) if i != h0]
    gap = np.linalg.norm(off[:, others] - off[:, h0][:, None, :], axis=2)
    close = gap.min(axis=0)
    screener = others[int(close.argmin())]
    when = int(gap[:, others.index(screener)].argmin())
    rolled = off[-1, screener, 0] - off[when, screener, 0] > 1.5
    if close.min() < 1.6 and rolled and ball[when, 0] < 24.5:
        return "pick_and_roll", {**ev, "screen_gap_m": round(float(close.min()), 2), "screen_frame": when, "why": "a teammate came within 1.6 m of the handler and then went to the basket"}
    passed = handler[-1] != h0
    if passed and ev["shot_distance_m"] > 6.0:
        return "spot_up", {**ev, "why": "a pass to a shooter who let it go from range"}
    return "isolation", {**ev, "spacing_m": round(float(gap.mean()), 1), "why": "one handler, teammates spread wide, no screen"}


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 1.0)
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(float(c - h), 3), round(float(c + h), 3))


def tendencies(events, situation=None):
    """Play shares (with 95% intervals) and points per possession for a team's possessions, overall or in one situation,
    plus how much each play is favoured in that situation against the team's overall habit (lift)."""
    overall = {p: sum(e["play"] == p for e in events) for p in world.PLAYS}
    sel = [e for e in events if situation is None or e["situation"] == situation]
    n = len(sel)
    rows = []
    for p in world.PLAYS:
        k = sum(e["play"] == p for e in sel)
        pts = [e["points"] for e in sel if e["play"] == p]
        base = overall[p] / max(1, len(events))
        rows.append({"play": p, "count": k, "share": round(k / n, 3) if n else 0, "share_95": wilson(k, n), "points_per_possession": round(float(np.mean(pts)), 3) if pts else None, "lift": round((k / n) / base, 2) if n and base else None})
    rows.sort(key=lambda r: -r["count"])
    return {"situation": situation or "all", "possessions": n, "plays": rows}


def lineup_estimates(events, lineups):
    """Points allowed per possession for each (lineup, play), shrunk toward the lineup's own average and the league's
    average for that play; the raw plus-minus beside it. events: possessions defended by our team."""
    league = {p: float(np.mean([e["points"] for e in events if e["play"] == p] or [1.0])) for p in world.PLAYS}
    out = {}
    for lu in lineups:
        mine = [e for e in events if e["lineup"] == lu["index"]]
        raw = float(np.mean([e["points"] for e in mine])) if mine else None
        shrunk_all = (sum(e["points"] for e in mine) + SHRINK_LINEUP * float(np.mean(list(league.values())))) / (len(mine) + SHRINK_LINEUP)
        per = {}
        for p in world.PLAYS:
            pts = [e["points"] for e in mine if e["play"] == p]
            prior = league[p] + (shrunk_all - float(np.mean(list(league.values()))))
            per[p] = {"n": len(pts), "estimate": round((sum(pts) + SHRINK_PLAY * prior) / (len(pts) + SHRINK_PLAY), 3), "raw": round(float(np.mean(pts)), 3) if pts else None}
        out[lu["index"]] = {"lineup": lu["index"], "players": lu["players"], "possessions": len(mine), "raw_points_allowed": round(raw, 3) if raw is not None else None, "estimate_overall": round(shrunk_all, 3), "by_play": per}
    return out, league


def simulate(est, tendency_by_situation, situation_mix, runs=3000, possessions=96, seed=0):
    """Points an opponent scores in a game against one of our lineups: each possession draws a situation, then the opponent's
    play for it, then points with the mean the lineup allows for that play. The scoring step uses the same shape as the
    generator (misses, twos, threes), which is the best case. -> dict"""
    r = np.random.default_rng(seed)
    sits = list(situation_mix)
    mix = np.array([situation_mix[s] for s in sits], dtype=float)
    mix /= mix.sum()
    tend = {s: np.asarray(v, dtype=float) / np.sum(v) for s, v in tendency_by_situation.items()}       # shares arrive rounded
    totals = np.zeros(runs)
    for k in range(runs):
        pts = 0
        for _ in range(possessions):
            s = sits[r.choice(len(sits), p=mix)]
            play = world.PLAYS[r.choice(len(world.PLAYS), p=tend[s])]
            pts += world.points_for(r, est["by_play"][play]["estimate"], play, 0.0)
        totals[k] = pts
    return {"mean": round(float(totals.mean()), 1), "p10": float(np.percentile(totals, 10)), "p90": float(np.percentile(totals, 90)), "samples": totals}

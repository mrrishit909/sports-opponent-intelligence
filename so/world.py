"""An invented basketball league: 8 teams, rosters, each team's hidden play-calling tendencies by game situation, each
defensive lineup's hidden quality against each play type, a season of possession logs, and for one upcoming opponent's last
game a tracking record (positions of ten players and the ball at 10 frames a second). Everything is a pure function of a seed.
Court: 28 x 15 m, the offence attacks the basket at x = 26.4, y = 7.5."""
import functools

import numpy as np

PLAYS = ["pick_and_roll", "isolation", "post_up", "spot_up", "transition"]
SITUATIONS = ["early_clock", "mid_clock", "late_clock"]           # shot clock > 16, 8 to 16, under 8 when the play starts
FPS = 10
BASKET = np.array([26.4, 7.5])
POINTS = {0: "miss", 2: "two", 3: "three"}
TEAMS = ["Riverbend", "Harbor", "Summit", "Prairie", "Delta", "Granite", "Lakeside", "Mesa"]
OURS, OPP = 0, 3                      # the club, and the next opponent
GAMES_PER_TEAM = 20
POSS_PER_GAME = 96


@functools.lru_cache(maxsize=8)
def build(seed=17):
    r = np.random.default_rng(seed)
    teams = []
    for k, name in enumerate(TEAMS):
        base = r.dirichlet([3, 2, 1.5, 3, 2])                                       # how often each play is called
        tend = {}
        for s in SITUATIONS:
            w = base * np.array([1.6, 1.3, 0.8, 0.7, 0.2] if s == "late_clock" else [0.8, 0.6, 0.8, 1.0, 2.5] if s == "early_clock" else [1, 1, 1, 1, 0.6])
            tend[s] = w / w.sum()
        players = [{"index": k * 12 + i, "name": f"{name[:3].upper()}-{i + 1:02d}", "position": ["PG", "SG", "SF", "PF", "C"][i % 5] if i < 10 else ["G", "F"][i % 2], "rating": float(r.normal(0, 1))} for i in range(12)]
        # five defensive lineups a coach actually uses, each with a hidden quality against each play (points allowed per possession, league average 1.02)
        lineups = []
        for u in range(5):
            ids = sorted(r.choice(12, 5, replace=False).tolist())
            q = 1.02 + 0.05 * r.normal(0, 1) + 0.08 * r.normal(0, 1, len(PLAYS))
            lineups.append({"index": u, "players": ids, "allowed": dict(zip(PLAYS, q.round(3).tolist()))})
        teams.append({"index": k, "name": name, "tendency": tend, "players": players, "lineups": lineups, "offence": float(r.normal(0, 0.05))})
    return {"seed": seed, "teams": teams}


def points_for(r, allowed, play, offence):
    """Outcome of one possession: 0, 2 or 3 points, with the expected value set by the defence's quality against that play."""
    mu = max(0.3, allowed + offence)
    three = 0.42 if play in ("spot_up", "transition") else 0.18
    p_score = min(0.75, mu / (2 * (1 - three) + 3 * three))
    if r.random() > p_score:
        return 0
    return 3 if r.random() < three else 2


def situation(clock):
    return "early_clock" if clock > 16 else "mid_clock" if clock >= 8 else "late_clock"


def game(w, offence, defence, seed):
    """One team on offence for POSS_PER_GAME possessions against another: the hidden play called, the defence's lineup, the outcome.
    -> list of possessions"""
    r = np.random.default_rng([w["seed"], seed])
    out, score_diff = [], 0
    for n in range(POSS_PER_GAME):
        clock = float(r.uniform(2, 24))
        s = situation(clock)
        play = PLAYS[r.choice(len(PLAYS), p=offence["tendency"][s])]
        lu = defence["lineups"][int(r.choice(5, p=[0.35, 0.25, 0.2, 0.12, 0.08]))]
        pts = points_for(r, lu["allowed"][play], play, offence["offence"])
        out.append({"n": n, "period": 1 + n // (POSS_PER_GAME // 4), "clock": round(clock, 1), "situation": s, "play": play, "lineup": lu["index"], "points": pts, "score_diff_before": score_diff})
        score_diff += pts - int(r.choice([0, 2, 3], p=[0.52, 0.33, 0.15]))
    return out


def season(w):
    """Every team's past games this season as (offence, defence, possessions). -> list"""
    out = []
    g = 0
    for rnd in range(GAMES_PER_TEAM):
        order = np.random.default_rng([w["seed"], 77, rnd]).permutation(len(TEAMS))
        for a, b in zip(order[::2], order[1::2]):
            for off, de in ((a, b), (b, a)):
                out.append({"game": g, "offence": int(off), "defence": int(de), "possessions": game(w, w["teams"][off], w["teams"][de], 1000 + g * 10 + off)})
            g += 1
    return out


def tracking(w, poss, seed):
    """Positions for one possession: five attackers, five defenders and the ball at FPS, drawn to the play's signature.
    -> frames [T, 11, 2] (index 10 is the ball) and the shot frame"""
    r = np.random.default_rng([w["seed"], seed])
    play = poss["play"]
    T = int(FPS * (r.uniform(4, 7) if play == "transition" else r.uniform(8, 16)))
    t = np.linspace(0, 1, T)
    off = np.zeros((T, 5, 2))
    spots = np.array([[20, 2.5], [20, 12.5], [23.5, 1.0], [23.5, 14.0], [25.5, 7.5]]) + r.normal(0, 0.6, (5, 2))      # a spread half-court set
    for i in range(5):
        off[:, i] = spots[i] + r.normal(0, 0.25, (T, 2)).cumsum(axis=0) * 0.15
    handler = 0
    if play == "pick_and_roll":
        screener, pop = 4, r.random() < 0.15                                                   # one screen in seven ends with the screener popping out instead of rolling
        off[:, handler, 0] = np.interp(t, [0, 0.3, 0.6, 1], [17, 19.5, 23, 24.5]); off[:, handler, 1] = np.interp(t, [0, 0.3, 0.6, 1], [7.5, 7.0, 9.5, 8.5])
        off[:, screener, 0] = np.interp(t, [0, 0.3, 0.6, 1], [23, 19.8, 20.5, 20.0] if pop else [23, 19.8, 24.5, 26]); off[:, screener, 1] = np.interp(t, [0, 0.3, 0.6, 1], [7.5, 7.6, 3.5, 2.5] if pop else [7.5, 7.6, 7.2, 7.4])
    elif play == "isolation":
        off[:, handler, 0] = np.interp(t, [0, 0.5, 0.8, 1], [18, 18.5, 23.5, 25]); off[:, handler, 1] = np.interp(t, [0, 0.5, 0.8, 1], [10, 10.5, 8, 7.8])
        for i in range(1, 5):
            off[:, i, 0] = off[:, i, 0].clip(19.5, 25); off[:, i, 1] = 14 - (i - 1) * 4.5 if i < 4 else 1.0
    elif play == "post_up":
        handler = 4
        off[:, handler, 0] = np.interp(t, [0, 0.4, 1], [24, 24.5, 25.8]); off[:, handler, 1] = np.interp(t, [0, 0.4, 1], [4.5, 5.5, 7.0])
    elif play == "spot_up":
        shooter = int(r.integers(1, 4))
        early = r.random() < 0.15                                                               # sometimes the pass comes at once and the shooter holds the ball
        off[:, handler, 0] = np.interp(t, [0, 0.5, 1], [18, 20, 20.5])
        off[:, shooter, 0] = np.interp(t, [0, 0.7, 1], [spots[shooter, 0], 21.5, 21.5]); off[:, shooter, 1] = np.interp(t, [0, 0.7, 1], [spots[shooter, 1], 1.5 if shooter == 2 else 13.5, 1.5 if shooter == 2 else 13.5])
        handler, cut = shooter, 0.1 if early else 0.7
    else:
        for i in range(5):
            off[:, i, 0] = np.interp(t, [0, 1], [3 + i * 1.5, 22 + (i % 3) * 1.5])
            off[:, i, 1] = np.interp(t, [0, 1], [2 + i * 2.8, 2 + i * 2.8]) + r.normal(0, 0.3, T)
    ball = off[:, handler].copy()
    if play == "spot_up":
        ball[: int(T * cut)] = off[: int(T * cut), 0]
    shot = T - 1
    de = off + np.array([1.0, 0]) + r.normal(0, 0.5, (T, 5, 2))                   # defenders shade a metre goalside of their man
    frames = np.concatenate([off, de, ball[:, None, :]], axis=1) + r.normal(0, 0.08, (T, 11, 2))
    return frames.round(2), shot


DEAD = 20                             # frames of dead ball between possessions in a tracking record


def match_tracking(w, possessions, seed):
    """A whole game's tracking record: possessions back to back with the ball held still at midcourt between them.
    -> frames [N, 11, 2], truth [(first_frame, last_frame, play)]"""
    frames, truth, at = [], [], 0
    for k, p in enumerate(possessions):
        fr, _ = tracking(w, p, seed * 1000 + k)
        truth.append((at, at + len(fr) - 1, p["play"]))
        frames.append(fr)
        at += len(fr)
        dead = np.tile(fr[-1], (DEAD, 1, 1))
        dead[:, 10] = [14.0, 7.5]
        frames.append(dead)
        at += DEAD
    return np.concatenate(frames), truth


def checksum(frames):
    """A checksum of a tracking record that survives a round trip through the database: positions to the centimetre."""
    import hashlib
    return hashlib.sha256((np.asarray(frames, dtype=float).round(2) + 0.0).tobytes()).hexdigest()       # + 0.0 turns -0.0 into 0.0

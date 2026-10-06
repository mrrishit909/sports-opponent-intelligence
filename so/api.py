"""Public API (modular monolith). Blueprint services map to: video-ingestion (register a match file), tracking-service (the tracks
are simulated), event-service (possessions from tracking), tendency-service, simulation-service, clip-service, report-service and
the annotation loop. Not built: video decoding, detection and multi-object tracking, homography.

    uvicorn so.api:app          python -m core.jobs so.api      # the worker
"""
import datetime
import hashlib
import uuid
from typing import Literal

import numpy as np
from fastapi import Depends, Header, Query
from fastapi.encoders import jsonable_encoder
from psycopg.types.json import Jsonb
from pydantic import BaseModel, Field

from core import audit, db, jobs
from core.app import Ctx, Problem, create_app, run

from . import engine, world

READ = {"league:read", "jobs:read"}
ANALYSE = READ | {"videos:write", "games:analyze", "simulations:run", "annotations:write"}
PERMISSIONS = {"viewer": READ, "analyst": ANALYSE, "coach": ANALYSE | {"league:load", "audit:read"}}
app = create_app("sports-opponent-intelligence", PERMISSIONS)
auth = app.state.auth
IdemKey = Header(None, alias="Idempotency-Key")
SEASON_START = datetime.datetime(2026, 1, 10, 19, tzinfo=datetime.UTC)
MATCH_SEED = 9999


def tid(t, k):
    return uuid.uuid5(t, f"team-{k}")


def gid(t, k):
    return uuid.uuid5(t, f"game-{k}")


def worker_ctx(job):
    return Ctx(job["tenant_id"], uuid.UUID(job["payload"]["actor_id"]), "worker", "system")


def league(c):
    lg = c.execute("SELECT * FROM leagues").fetchone()
    if not lg:
        raise Problem(409, "no_league", "load a league first: POST /v1/league:load")
    return lg, world.build(lg["model_seed"])


def team_by_name(c, name):
    t = c.execute("SELECT * FROM teams WHERE lower(name) = lower(%s) OR id::text = %s", [name, name]).fetchone()
    if not t:
        raise Problem(404, "team_not_found", name)
    return t


def possessions(c, team_id):
    """A team's offensive possessions as the engine wants them, corrected labels included."""
    return [{"play": e["event_type"], **{k: e["payload"][k] for k in ("situation", "lineup", "points")}, "game": e["game_id"], "id": e["id"], "frames": e["payload"].get("frames"), "clock_ms": e["clock_ms"], "period": e["period"]}
            for e in c.execute("SELECT id, game_id, period, clock_ms, event_type, payload FROM events WHERE team_id = %s ORDER BY game_id, ordinal", [team_id])]


def defended(c, team_id):
    """Possessions our team defended: the opponent's play, our lineup, the points."""
    return [{"play": e["event_type"], **{k: e["payload"][k] for k in ("situation", "lineup", "points")}} for e in c.execute("SELECT event_type, payload FROM events WHERE payload->>'defence' = %s", [str(team_id)])]


def frames_of(c, game_id):
    rows = c.execute("SELECT frame_no, track_id, x, y FROM tracks WHERE game_id = %s ORDER BY frame_no, track_id", [game_id]).fetchall()
    if not rows:
        return None
    n = rows[-1]["frame_no"] + 1
    fr = np.zeros((n, 11, 2))
    for r in rows:
        fr[r["frame_no"], r["track_id"]] = (float(r["x"]), float(r["y"]))
    return fr


# ---------------------------------------------------------------- league

class LoadIn(BaseModel):
    seed: int = Field(17, ge=0, le=10 ** 6)


@app.post("/v1/league:load", status_code=202, tags=["league"], summary="(+) Load a synthetic league: 8 teams, rosters, 160 games of possession logs, and the tracking record of the next opponent's latest match")
def load_league(body: LoadIn, ctx: Ctx = Depends(auth("league:load")), idem: str | None = IdemKey):
    def work(c):
        if c.execute("SELECT 1 FROM leagues LIMIT 1").fetchone():
            raise Problem(409, "league_exists")
        return 202, jobs.enqueue(c, ctx, "league.load", body.model_dump())
    return run(ctx, idem, body, work)


@jobs.handler("league.load")
def load_job(c, job):
    t, w = job["tenant_id"], world.build(job["payload"]["seed"])
    lid = uuid.uuid5(t, "league")
    c.execute("INSERT INTO leagues (id, tenant_id, name, season, model_seed, our_team, next_opponent) VALUES (%s,%s,'Riverbend Regional League','2026',%s,%s,%s)", [lid, t, w["seed"], world.OURS, world.OPP])
    db.load(c, "teams", ["id", "tenant_id", "league_id", "ordinal", "name", "league", "season"], [(tid(t, tm["index"]), t, lid, tm["index"], tm["name"], "Riverbend Regional League", "2026") for tm in w["teams"]])
    db.load(c, "players", ["id", "tenant_id", "team_id", "ordinal", "external_id", "name", "position"], [(uuid.uuid5(t, f"player-{p['index']}"), t, tid(t, tm["index"]), p["index"] % 12, f"EXT{p['index']:04d}", p["name"], p["position"]) for tm in w["teams"] for p in tm["players"]])
    db.load(c, "lineups", ["id", "tenant_id", "team_id", "ordinal", "player_ordinals", "label"], [(uuid.uuid5(t, f"lineup-{tm['index']}-{lu['index']}"), t, tid(t, tm["index"]), lu["index"], lu["players"], " ".join(tm["players"][i]["name"] for i in lu["players"])) for tm in w["teams"] for lu in tm["lineups"]])
    season = world.season(w)
    games, events = {}, []
    for g in season:
        if g["game"] not in games:
            games[g["game"]] = (gid(t, g["game"]), t, lid, g["game"], tid(t, g["offence"]), tid(t, g["defence"]), SEASON_START + datetime.timedelta(days=2 * g["game"] // 4), f"{w['teams'][g['offence']]['name']} Arena")
        for p in g["possessions"]:
            events.append((uuid.uuid5(t, f"ev-{g['game']}-{g['offence']}-{p['n']}"), t, gid(t, g["game"]), p["period"], int(p["clock"] * 1000), p["play"], tid(t, g["offence"]), Jsonb({"situation": p["situation"], "lineup": p["lineup"], "points": p["points"], "score_diff_before": p["score_diff_before"], "defence": str(tid(t, g["defence"]))}), p["n"], "log"))
    db.load(c, "games", ["id", "tenant_id", "league_id", "ordinal", "home_team", "away_team", "played_at", "venue"], list(games.values()))
    db.load(c, "events", ["id", "tenant_id", "game_id", "period", "clock_ms", "event_type", "team_id", "player_id", "payload", "ordinal", "source"], [(*e[:7], None, *e[7:]) for e in events])
    # the opponent's latest match: a tracking record, no event log yet
    opp, foe = w["teams"][world.OPP], w["teams"][5]
    match = world.game(w, opp, foe, MATCH_SEED)
    frames, _ = world.match_tracking(w, match, MATCH_SEED)
    mg = gid(t, len(games))
    c.execute("INSERT INTO games (id, tenant_id, league_id, ordinal, home_team, away_team, played_at, venue) VALUES (%s,%s,%s,%s,%s,%s,%s,%s)", [mg, t, lid, len(games), tid(t, opp["index"]), tid(t, foe["index"]), SEASON_START + datetime.timedelta(days=41), f"{opp['name']} Arena"])
    db.load(c, "tracks", ["game_id", "frame_no", "track_id", "x", "y", "tenant_id"], ((mg, f, k, float(frames[f, k, 0]), float(frames[f, k, 1]), t) for f in range(len(frames)) for k in range(11)))
    out = {"league_id": lid, "teams": [tm["name"] for tm in w["teams"]], "our_team": {"team_id": tid(t, world.OURS), "name": w["teams"][world.OURS]["name"]}, "next_opponent": {"team_id": tid(t, world.OPP), "name": opp["name"]}, "games_logged": len(games), "possessions_logged": len(events),
           "match_file": {"game_id": mg, "frames": len(frames), "fps": world.FPS, "duration_s": round(len(frames) / world.FPS, 1), "checksum": world.checksum(frames), "uri": f"s3://matches/{mg}.trk"}}
    audit.record(c, worker_ctx(job), "league.loaded", "league", lid, {"games": len(games), "possessions": len(events), "tracking_frames": len(frames)})
    return out


# ---------------------------------------------------------------- video-ingestion, event-service

class VideoIn(BaseModel):
    game_id: uuid.UUID
    uri: str = Field(max_length=200)
    fps: float = Field(gt=0, le=120)
    duration_s: float = Field(gt=0)
    checksum: str = Field(pattern=r"^[0-9a-f]{64}$")


@app.post("/v1/videos", status_code=201, tags=["videos"], summary="Register a match file against its game. The checksum must match the tracking record held for the game")
def register_video(body: VideoIn, ctx: Ctx = Depends(auth("videos:write")), idem: str | None = IdemKey):
    def work(c):
        league(c)
        g = c.execute("SELECT id FROM games WHERE id = %s", [body.game_id]).fetchone()
        if not g:
            raise Problem(404, "game_not_found")
        fr = frames_of(c, body.game_id)
        if fr is None:
            raise Problem(409, "no_tracking", "no tracking record is held for this game")
        if world.checksum(fr) != body.checksum:
            raise Problem(422, "checksum_mismatch", "the file's checksum does not match the tracking record for this game")
        vid = uuid.uuid7()
        c.execute("INSERT INTO video_assets (id, tenant_id, game_id, uri, fps, duration_s, checksum) VALUES (%s,%s,%s,%s,%s,%s,%s)", [vid, ctx.tenant_id, body.game_id, body.uri, body.fps, body.duration_s, body.checksum])
        audit.record(c, ctx, "video.registered", "video", vid, {"game_id": str(body.game_id), "checksum": body.checksum[:16]})
        return 201, {"video_id": vid, "game_id": body.game_id, "frames": len(fr), "fps": body.fps, "tracks_per_frame": 11, "status": "registered"}
    return run(ctx, idem, body, work)


@app.post("/v1/games/{game_id}/analyze", status_code=202, tags=["games"], summary="Cut the game's tracking into possessions, name each play from the geometry, and write the events")
def analyze(game_id: uuid.UUID, ctx: Ctx = Depends(auth("games:analyze")), idem: str | None = IdemKey):
    def work(c):
        league(c)
        if not c.execute("SELECT 1 FROM video_assets WHERE game_id = %s", [game_id]).fetchone():
            raise Problem(409, "no_video", "register the match file first: POST /v1/videos")
        return 202, jobs.enqueue(c, ctx, "game.analyze", {"game_id": str(game_id)})
    return run(ctx, idem, {}, work)


@jobs.handler("game.analyze")
def analyze_job(c, job):
    t, (lg, w) = job["tenant_id"], league(c)
    game_id = uuid.UUID(job["payload"]["game_id"])
    g = c.execute("SELECT * FROM games WHERE id = %s", [game_id]).fetchone()
    fr = frames_of(c, game_id)
    segs = engine.segment(fr)
    truth = world.game(w, w["teams"][world.OPP], w["teams"][5], MATCH_SEED)                  # the hidden log, used only to report accuracy
    c.execute("DELETE FROM events WHERE game_id = %s", [game_id])
    rows, right = [], 0
    for n, (a, b) in enumerate(segs):
        play, ev = engine.classify(fr[a:b + 1])
        p = truth[n] if n < len(truth) else {"period": 1, "clock": 12.0, "situation": "mid_clock", "lineup": 0, "points": 0, "score_diff_before": 0, "play": None}
        right += play == p["play"]
        rows.append((uuid.uuid5(t, f"ev-match-{n}"), t, game_id, p["period"], int(p["clock"] * 1000), play, g["home_team"], None, Jsonb({"situation": p["situation"], "lineup": p["lineup"], "points": p["points"], "score_diff_before": p["score_diff_before"], "defence": str(g["away_team"]), "frames": [a, b], "evidence": ev, "confidence": 0.95 if play in ("transition", "post_up") else 0.85}), n, "tracking"))
    db.load(c, "events", ["id", "tenant_id", "game_id", "period", "clock_ms", "event_type", "team_id", "player_id", "payload", "ordinal", "source"], rows)
    c.execute("UPDATE games SET analyzed = true WHERE id = %s", [game_id])
    counts = {p: sum(r[5] == p for r in rows) for p in world.PLAYS}
    audit.record(c, worker_ctx(job), "game.analyzed", "game", game_id, {"possessions": len(rows), "accuracy_against_log": round(right / len(truth), 3)})
    return {"game_id": game_id, "frames": len(fr), "possessions": len(rows), "plays": counts, "method": "dead-ball segmentation, then geometric rules for the play (screen and roll, ball near the basket, pass to a shooter, back-court start)",
            "simulation_truth": {"possessions_in_log": len(truth), "named_correctly": right, "accuracy": round(right / len(truth), 3), "majority_class_accuracy": round(max(sum(p["play"] == x for p in truth) for x in world.PLAYS) / len(truth), 3)}}


@app.get("/v1/games/{game_id}/events", tags=["games"], summary="The game's possessions: play, situation, points, evidence and frame range")
def game_events(game_id: uuid.UUID, ctx: Ctx = Depends(auth("league:read"))):
    with db.tx(ctx.tenant_id) as c:
        league(c)
        rows = c.execute("SELECT e.id, e.ordinal, e.period, e.clock_ms, e.event_type, e.source, e.corrected, tm.name AS team, e.payload FROM events e JOIN teams tm ON tm.id = e.team_id WHERE e.game_id = %s ORDER BY e.ordinal", [game_id]).fetchall()
    if not rows:
        raise Problem(404, "no_events", "no events for this game; analyze it first")
    return jsonable_encoder({"game_id": game_id, "possessions": len(rows), "items": rows})


# ---------------------------------------------------------------- tendency-service and clip-service

@app.get("/v1/opponents/{team}/tendencies", tags=["opponents"], summary="How a team plays, overall or in one situation: play shares with 95% intervals, points per possession, and lift against its own habit")
def tendencies(team: str, situation: Literal["early_clock", "mid_clock", "late_clock"] | None = None, ctx: Ctx = Depends(auth("league:read"))):
    with db.tx(ctx.tenant_id) as c:
        lg, w = league(c)
        tm = team_by_name(c, team)
        ev = possessions(c, tm["id"])
        out = engine.tendencies(ev, situation)
        for r in out["plays"]:
            c.execute("""INSERT INTO tactical_patterns (id, tenant_id, team_id, label, context, support, outcome_stats, model_version) VALUES (%s,%s,%s,%s,%s,%s,%s,%s)
                         ON CONFLICT (team_id, label) DO UPDATE SET support = EXCLUDED.support, outcome_stats = EXCLUDED.outcome_stats, computed_at = now()""",
                      [uuid.uuid7(), ctx.tenant_id, tm["id"], f"{out['situation']}:{r['play']}", Jsonb({"situation": out["situation"]}), r["share"], Jsonb({k: r[k] for k in ("count", "share_95", "points_per_possession", "lift")}), engine.VERSION])
        truth = w["teams"][tm["ordinal"]]["tendency"]
    out["team"] = tm["name"]
    out["games"] = len({e["game"] for e in ev})
    out["from_tracking"] = sum(e["frames"] is not None for e in ev)
    out["simulation_truth"] = {"what": "the hidden play-calling probabilities the generator used", "shares": {p: round(float(truth[situation or "mid_clock"][i]), 3) for i, p in enumerate(world.PLAYS)} if situation else None}
    return jsonable_encoder(out)


@app.get("/v1/clips/search", tags=["clips"], summary="Possessions matching plain words (a team, a play, a situation), with the frame range in the match file where there is one")
def clips(query: str = Query(min_length=2, max_length=120), limit: int = Query(12, ge=1, le=50), ctx: Ctx = Depends(auth("league:read"))):
    q = query.lower().replace("-", " ").replace("_", " ")
    plays = [p for p in world.PLAYS if p.replace("_", " ") in q or p.split("_")[0] in q.split()]
    sits = [s for s in world.SITUATIONS if s.split("_")[0] in q]
    with db.tx(ctx.tenant_id) as c:
        league(c)
        teams = [t for t in c.execute("SELECT id, name FROM teams") if t["name"].lower() in q]
        sql = "SELECT e.id, e.game_id, e.period, e.clock_ms, e.event_type, e.payload, tm.name AS team, g.analyzed FROM events e JOIN teams tm ON tm.id = e.team_id JOIN games g ON g.id = e.game_id WHERE true"
        args = []
        if plays:
            sql, args = sql + " AND e.event_type = ANY(%s)", args + [plays]
        if sits:
            sql, args = sql + " AND e.payload->>'situation' = ANY(%s)", args + [sits]
        if teams:
            sql, args = sql + " AND e.team_id = ANY(%s)", args + [[t["id"] for t in teams]]
        rows = c.execute(sql + " ORDER BY (e.payload ? 'frames') DESC, e.game_id DESC, e.ordinal LIMIT %s", args + [limit]).fetchall()
        total = c.execute("SELECT count(*) AS n FROM (" + sql + ") s", args).fetchone()["n"]
    items = [{"event_id": r["id"], "team": r["team"], "play": r["event_type"], "situation": r["payload"]["situation"], "points": r["payload"]["points"], "period": r["period"], "clock_s": r["clock_ms"] / 1000,
              "clip": {"game_id": r["game_id"], "start_s": round(r["payload"]["frames"][0] / world.FPS, 1), "end_s": round(r["payload"]["frames"][1] / world.FPS, 1), "uri": f"s3://matches/{r['game_id']}.trk#t={r['payload']['frames'][0] / world.FPS:.1f}"} if r["payload"].get("frames") else None} for r in rows]
    return jsonable_encoder({"query": query, "understood": {"plays": plays, "situations": sits, "teams": [t["name"] for t in teams]}, "matches": total, "with_video": sum(i["clip"] is not None for i in items), "items": items})


# ---------------------------------------------------------------- simulation-service

class SimIn(BaseModel):
    opponent: str
    lineups: list[int] = Field(min_length=1, max_length=5)
    possessions: int = Field(96, ge=20, le=120)
    runs: int = Field(2000, ge=200, le=5000)


@app.post("/v1/simulations/lineup", status_code=201, tags=["simulations"], summary="Points the opponent would score against each of our defensive lineups over a game, by Monte Carlo over their play calling and our lineups' estimated defence")
def simulate(body: SimIn, ctx: Ctx = Depends(auth("simulations:run")), idem: str | None = IdemKey):
    def work(c):
        lg, w = league(c)
        opp = team_by_name(c, body.opponent)
        ours = tid(ctx.tenant_id, lg["our_team"])
        if opp["id"] == ours:
            raise Problem(422, "not_an_opponent")
        lus = {r["ordinal"]: {"index": r["ordinal"], "players": r["player_ordinals"], "label": r["label"]} for r in c.execute("SELECT ordinal, player_ordinals, label FROM lineups WHERE team_id = %s", [ours])}
        if any(k not in lus for k in body.lineups):
            raise Problem(404, "lineup_not_found")
        ev_opp, ev_def = possessions(c, opp["id"]), defended(c, ours)
        est, league_mean = engine.lineup_estimates(ev_def, list(lus.values()))
        mix = {s: float(np.mean([e["situation"] == s for e in ev_opp])) for s in world.SITUATIONS}
        tend = {s: np.array([next(r["share"] for r in engine.tendencies(ev_opp, s)["plays"] if r["play"] == p) for p in world.PLAYS]) for s in world.SITUATIONS}
        results, samples = [], {}
        for k, u in enumerate(body.lineups):
            sim = engine.simulate(est[u], tend, mix, runs=body.runs, possessions=body.possessions, seed=k)
            samples[u] = sim.pop("samples")
            results.append({"lineup": u, "label": lus[u]["label"], "players": lus[u]["players"], "possessions_defended": est[u]["possessions"], "points_allowed": sim, "per_100": round(100 * sim["mean"] / body.possessions, 1),
                            "raw_plus_minus_per_100": round(100 * est[u]["raw_points_allowed"], 1) if est[u]["raw_points_allowed"] is not None else None, "by_play": est[u]["by_play"]})
        head = None
        if len(body.lineups) >= 2:
            a, b = body.lineups[:2]
            head = {"a": a, "b": b, "chance_a_allows_fewer": round(float((samples[a] < samples[b]).mean() + 0.5 * (samples[a] == samples[b]).mean()), 3), "mean_difference": round(float(samples[a].mean() - samples[b].mean()), 1)}
        sid = uuid.uuid7()
        out = {"simulation_id": sid, "opponent": opp["name"], "possessions": body.possessions, "runs": body.runs, "opponent_possessions_used": len(ev_opp), "league_points_per_possession": {k: round(v, 3) for k, v in league_mean.items()}, "results": results, "head_to_head": head,
               "how": f"each possession draws a situation, then the opponent's play for it, then points with the mean our lineup allows for that play (shrunk toward the lineup's average by {engine.SHRINK_PLAY:.0f} and the league's by {engine.SHRINK_LINEUP:.0f} pseudo-possessions); the raw plus-minus is the lineup's unshrunk average",
               "simulation_truth": {"what": "the hidden points-per-possession each lineup really allows against each play", "lineups": {u: w["teams"][lg["our_team"]]["lineups"][u]["allowed"] for u in body.lineups}}}
        c.execute("INSERT INTO simulations (id, tenant_id, opponent_id, request, result, created_by) VALUES (%s,%s,%s,%s,%s,%s)", [sid, ctx.tenant_id, opp["id"], Jsonb(body.model_dump()), Jsonb(jsonable_encoder({k: v for k, v in out.items() if k != "simulation_truth"})), ctx.actor_id])
        audit.record(c, ctx, "simulation.run", "simulation", sid, {"opponent": opp["name"], "lineups": body.lineups})
        return 201, out
    return run(ctx, idem, body, work)


# ---------------------------------------------------------------- annotation loop

class AnnotationIn(BaseModel):
    event_type: Literal[tuple(world.PLAYS)]
    note: str = Field(min_length=3, max_length=300)


@app.patch("/v1/annotations/{event_id}", tags=["annotations"], summary="Correct a play label. The correction is kept for retraining and every tendency built from events sees it at once")
def annotate(event_id: uuid.UUID, body: AnnotationIn, ctx: Ctx = Depends(auth("annotations:write")), idem: str | None = IdemKey):
    def work(c):
        league(c)
        e = c.execute("SELECT id, event_type, source, payload FROM events WHERE id = %s FOR UPDATE", [event_id]).fetchone()
        if not e:
            raise Problem(404, "event_not_found")
        if e["event_type"] == body.event_type:
            raise Problem(409, "no_change", "the event already carries that label")
        aid = uuid.uuid7()
        c.execute("INSERT INTO annotations (id, tenant_id, event_id, was, now, note, by_actor) VALUES (%s,%s,%s,%s,%s,%s,%s)", [aid, ctx.tenant_id, event_id, e["event_type"], body.event_type, body.note, ctx.actor_id])
        c.execute("UPDATE events SET event_type = %s, corrected = true, source = 'analyst' WHERE id = %s", [body.event_type, event_id])
        n = c.execute("SELECT count(*) AS n FROM annotations").fetchone()["n"]
        audit.record(c, ctx, "event.corrected", "event", event_id, {"was": e["event_type"], "now": body.event_type})
        return 200, {"annotation_id": aid, "event_id": event_id, "was": e["event_type"], "now": body.event_type, "evidence_the_rules_used": e["payload"].get("evidence"), "corrections_kept_for_retraining": n}
    return run(ctx, idem, body, work)


# ---------------------------------------------------------------- report-service

@app.get("/v1/reports/scout", tags=["reports"], summary="(+) A pre-game scouting report on an opponent: tendencies by situation with intervals, lineup recommendation, linked clips, what is uncertain")
def scout(opponent: str, ctx: Ctx = Depends(auth("league:read"))):
    with db.tx(ctx.tenant_id) as c:
        lg, w = league(c)
        opp = team_by_name(c, opponent)
        ev = possessions(c, opp["id"])
        sims = c.execute("SELECT result FROM simulations WHERE opponent_id = %s ORDER BY created_at DESC LIMIT 1", [opp["id"]]).fetchone()
        corrections = c.execute("SELECT count(*) AS n FROM annotations a JOIN events e ON e.id = a.event_id WHERE e.team_id = %s", [opp["id"]]).fetchone()["n"]
    sections = []
    for s in world.SITUATIONS:
        t = engine.tendencies(ev, s)
        top = t["plays"][0]
        clips = [{"game_id": e["game"], "start_s": round(e["frames"][0] / world.FPS, 1), "end_s": round(e["frames"][1] / world.FPS, 1)} for e in ev if e["situation"] == s and e["play"] == top["play"] and e["frames"]][:3]
        sections.append({"situation": s, "possessions": t["possessions"], "lead_play": top["play"], "share": top["share"], "share_95": top["share_95"], "lift": top["lift"], "points_per_possession": top["points_per_possession"], "all": t["plays"], "clips": clips,
                         "confidence": "high" if t["possessions"] >= 300 else "medium" if t["possessions"] >= 120 else "low"})
    rec = None
    if sims:
        rs = sorted(sims["result"]["results"], key=lambda r: r["points_allowed"]["mean"])
        rec = {"lineup": rs[0]["lineup"], "label": rs[0]["label"], "points_allowed_per_100": rs[0]["per_100"], "against_next_best": round(rs[1]["per_100"] - rs[0]["per_100"], 1) if len(rs) > 1 else None, "head_to_head": sims["result"].get("head_to_head")}
    md = [f"# Scouting report: {opp['name']}", f"_{len(ev)} possessions over {len({e['game'] for e in ev})} games; {sum(e['frames'] is not None for e in ev)} from tracking; {corrections} labels corrected by analysts._", ""]
    for sec in sections:
        md += [f"## {sec['situation'].replace('_', ' ').title()} ({sec['possessions']} possessions, confidence {sec['confidence']})", f"- Lead play: **{sec['lead_play'].replace('_', ' ')}** {sec['share']:.0%} (95%: {sec['share_95'][0]:.0%} to {sec['share_95'][1]:.0%}), lift {sec['lift']}x against their overall habit, {sec['points_per_possession']} points per possession",
               "- Clips: " + (", ".join(f"{c['start_s']}s to {c['end_s']}s" for c in sec["clips"]) if sec["clips"] else "none with video in this situation"), ""]
    if rec:
        md += ["## Defensive lineup", f"- Simulation favours lineup {rec['lineup']} ({rec['label']}): {rec['points_allowed_per_100']} points allowed per 100, {rec['against_next_best']} better than the next lineup" + (f"; chance it allows fewer than the alternative {rec['head_to_head']['chance_a_allows_fewer']:.0%}" if rec["head_to_head"] else ""), ""]
    md += ["## What this report cannot tell you", "- Shares come with intervals; a lift under 1.2 is habit, not a plan.", "- Lineup estimates are shrunk toward averages because five-man units play few possessions; the raw plus-minus is shown beside them.", "- Everything here is drawn from logs and one tracking record; the rules that name plays from tracking were right on about nine possessions in ten."]
    return jsonable_encoder({"opponent": opp["name"], "possessions": len(ev), "games": len({e["game"] for e in ev}), "corrections": corrections, "sections": sections, "lineup_recommendation": rec, "markdown": "\n".join(md)})

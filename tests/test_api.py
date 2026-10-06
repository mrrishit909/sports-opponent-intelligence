"""Integration, end-to-end and security tests against a real Postgres."""
import uuid

import pytest

from core import db, jobs, scenario
from so import api, world

from .conftest import bearer

COACH, ANALYST, VIEWER, OTHER = bearer("club", "coach"), bearer("club", "analyst"), bearer("club", "viewer"), bearer("other", "coach")
ZERO = "00000000-0000-0000-0000-000000000000"


def test_nothing_works_before_a_league_is_loaded(client):
    assert client.get("/v1/opponents/Prairie/tendencies", headers=VIEWER).json()["code"] == "no_league" and client.post("/v1/simulations/lineup", headers=ANALYST, json={"opponent": "x", "lineups": [0]}).json()["code"] == "no_league"


@pytest.fixture(scope="module")
def demo(client):
    results, _ = scenario.run(client, drain=jobs.drain)
    return results


def one(sql, params=(), tenant=None):
    with db.tx(tenant) as c:
        return c.execute(sql, params).fetchone()


def test_demo_journey(demo):
    load = demo["load"]["result"]
    assert load["games_logged"] == 80 and load["possessions_logged"] == 15360 == one("SELECT count(*) AS n FROM events WHERE source = 'log'")["n"] and load["match_file"]["frames"] == one("SELECT count(DISTINCT frame_no) AS n FROM tracks")["n"]
    assert demo["video"]["status"] == "registered"
    a = demo["analyze"]["result"]
    assert a["possessions"] == 96 == one("SELECT count(*) AS n FROM events WHERE source IN ('tracking', 'analyst')")["n"] and a["simulation_truth"]["accuracy"] > 0.8 > a["simulation_truth"]["majority_class_accuracy"]
    assert demo["events"]["possessions"] == 96 and all("evidence" in e["payload"] and e["payload"]["frames"][0] < e["payload"]["frames"][1] for e in demo["events"]["items"])
    t = demo["tend"]
    assert t["situation"] == "late_clock" and t["plays"][0]["play"] == "pick_and_roll" and t["plays"][0]["lift"] > 1.3 and t["from_tracking"] > 0 and abs(sum(r["share"] for r in t["plays"]) - 1) < 0.01
    assert all(r["share_95"][0] <= r["share"] <= r["share_95"][1] for r in t["plays"]) and one("SELECT count(*) AS n FROM tactical_patterns")["n"] >= 5
    c = demo["clips"]
    assert c["understood"] == {"plays": ["pick_and_roll"], "situations": ["late_clock"], "teams": ["Prairie"]} and c["with_video"] > 0 and all(i["play"] == "pick_and_roll" and i["situation"] == "late_clock" for i in c["items"])
    s = demo["sim"]
    assert [r["lineup"] for r in s["results"]] == [0, 3] and 0 <= s["head_to_head"]["chance_a_allows_fewer"] <= 1 and all(r["points_allowed"]["p10"] <= r["points_allowed"]["mean"] <= r["points_allowed"]["p90"] for r in s["results"])
    f = demo["fix"]
    assert f["was"] != f["now"] and f["corrections_kept_for_retraining"] == 1 and one("SELECT event_type, corrected, source FROM events WHERE id = %s", [f["event_id"]]) == {"event_type": f["now"], "corrected": True, "source": "analyst"}
    before = next(r["count"] for r in demo["tend"]["plays"] if r["play"] == f["now"]) if demo["tend2"]["situation"] == demo["tend"]["situation"] else None
    assert demo["tend2"]["possessions"] >= 1 and (before is None or next(r["count"] for r in demo["tend2"]["plays"] if r["play"] == f["now"]) == before + 1)
    r = demo["report"]
    assert r["opponent"] == "Prairie" and len(r["sections"]) == 3 and r["lineup_recommendation"]["lineup"] in (0, 3) and "cannot tell you" in r["markdown"] and r["corrections"] == 1
    assert demo["audit"]["chain_valid"] and {"league.loaded", "video.registered", "game.analyzed", "simulation.run", "event.corrected"} <= {e["action"] for e in demo["audit"]["events"]}


def test_video_and_analysis_validation(client, demo, seeded):
    m = demo["load"]["result"]["match_file"]
    post = lambda **kw: client.post("/v1/videos", headers=ANALYST, json={"game_id": m["game_id"], "uri": "s3://x", "fps": 10, "duration_s": 100, "checksum": m["checksum"], **kw})     # noqa: E731
    assert post(checksum="0" * 64).json()["code"] == "checksum_mismatch" and post(checksum="zz").status_code == 422 and post(game_id=ZERO).json()["code"] == "game_not_found"
    logged = str(api.gid(seeded["club"], 0))
    assert post(game_id=logged).json()["code"] == "no_tracking" and client.post(f"/v1/games/{logged}/analyze", headers=ANALYST).json()["code"] == "no_video"
    assert client.get(f"/v1/games/{ZERO}/events", headers=VIEWER).json()["code"] == "no_events"


def test_tendency_clip_and_simulation_validation(client, demo):
    assert client.get("/v1/opponents/Nobody/tendencies", headers=VIEWER).json()["code"] == "team_not_found" and client.get("/v1/opponents/Prairie/tendencies?situation=garbage_time", headers=VIEWER).status_code == 422
    all_ = client.get("/v1/opponents/Prairie/tendencies", headers=VIEWER).json()
    assert all_["situation"] == "all" and all_["possessions"] == 2016 and all(r["lift"] == 1.0 for r in all_["plays"])
    c = client.get("/v1/clips/search?query=post+up", headers=VIEWER).json()
    assert c["understood"]["plays"] == ["post_up"] and c["matches"] > 1000 and client.get("/v1/clips/search?query=x", headers=VIEWER).status_code == 422
    post = lambda **kw: client.post("/v1/simulations/lineup", headers=ANALYST, json={"opponent": "Prairie", "lineups": [1], "runs": 200, **kw}).json()     # noqa: E731
    assert post(lineups=[9])["code"] == "lineup_not_found" and post(opponent="Riverbend")["code"] == "not_an_opponent" and post(opponent="Nobody")["code"] == "team_not_found"
    one_ = post()
    assert one_["head_to_head"] is None and len(one_["results"]) == 1


def test_annotation_rules(client, demo):
    eid = demo["events"]["items"][5]["id"]
    now = one("SELECT event_type FROM events WHERE id = %s", [eid])["event_type"]
    assert client.patch(f"/v1/annotations/{eid}", headers=ANALYST, json={"event_type": now, "note": "same label"}).json()["code"] == "no_change"
    other = next(p for p in world.PLAYS if p != now)
    r = client.patch(f"/v1/annotations/{eid}", headers=ANALYST, json={"event_type": other, "note": "watched the clip"}).json()
    assert r["now"] == other and r["corrections_kept_for_retraining"] == 2 and client.patch(f"/v1/annotations/{ZERO}", headers=ANALYST, json={"event_type": other, "note": "nothing"}).status_code == 404
    assert client.patch(f"/v1/annotations/{eid}", headers=ANALYST, json={"event_type": "dunk_contest", "note": "nothing"}).status_code == 422


def test_roles(client, demo):
    assert client.get("/v1/opponents/Prairie/tendencies").status_code == 401 and client.get("/v1/reports/scout?opponent=Prairie", headers={"Authorization": "Bearer nope"}).status_code == 401
    for path, payload in (("/v1/videos", {}), ("/v1/simulations/lineup", {})):
        assert client.post(path, headers=VIEWER, json=payload).status_code == 403, path
    assert client.patch(f"/v1/annotations/{ZERO}", headers=VIEWER, json={"event_type": "post_up", "note": "nothing"}).status_code == 403
    assert client.post("/v1/league:load", headers=ANALYST, json={}).status_code == 403 and client.get("/v1/audit", headers=ANALYST).status_code == 403 and client.get("/v1/audit", headers=COACH).status_code == 200


def test_another_club_sees_nothing(client, demo, seeded):
    assert client.get("/v1/opponents/Prairie/tendencies", headers=OTHER).json()["code"] == "no_league" and client.get("/v1/clips/search?query=pick+and+roll", headers=OTHER).json()["code"] == "no_league"
    for table in ("leagues", "teams", "players", "lineups", "games", "video_assets", "tracks", "events", "annotations", "tactical_patterns", "simulations"):
        assert one(f"SELECT count(*) AS n FROM {table}", tenant=seeded["other"])["n"] == 0 < one(f"SELECT count(*) AS n FROM {table}", tenant=seeded["club"])["n"], table
    with pytest.raises(Exception, match="row-level security"), db.tx(seeded["other"]) as c:
        c.execute("INSERT INTO leagues (id, tenant_id, name, season, model_seed, our_team, next_opponent) VALUES (%s,%s,'x','2026',1,0,1)", [uuid.uuid4(), seeded["club"]])


def test_idempotent_writes(client, demo):
    body = {"opponent": "Prairie", "lineups": [0, 3], "possessions": 96, "runs": 2000}
    again = client.post("/v1/simulations/lineup", headers={**ANALYST, "Idempotency-Key": "demo-1:sim"}, json=body)
    assert again.status_code == 201 and again.headers["Idempotent-Replay"] == "true" and again.json()["simulation_id"] == demo["sim"]["simulation_id"]
    assert client.post("/v1/simulations/lineup", headers={**ANALYST, "Idempotency-Key": "demo-1:sim"}, json={**body, "runs": 300}).json()["code"] == "idempotency_key_reused"
    assert client.post("/v1/league:load", headers=COACH, json={"seed": 17}).json()["code"] == "league_exists"

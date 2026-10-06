# AI Sports Strategy & Opponent Intelligence Platform

For a basketball club's analysts and coaches: it takes an opponent's match as a tracking record, cuts it into possessions and names
each play, learns the opponent's habits by game situation with honest intervals, simulates which of our defensive lineups to use,
lets an analyst correct a mis-named play, and writes a scouting report with linked clips and a section on what it cannot tell you.

Built from blueprint 4 of "Advanced Engineering Build Book, Volume III" as a **vertical slice**: the demo scenario end to end,
with the platform parts real and the rest listed under [Not built](#not-built-and-why).

**The league, its logs and the tracking record come from a simulator in this repository. There is no video: the tracks are drawn
by the generator, not detected, and the play rules were written for the generator's signatures.**

## Run it

```bash
docker compose up --build        # migrates, seeds, serves http://localhost:8214/ui/ with one worker
docker compose run --rm test     # 13 tests against a throwaway database (about 15 s)
```

Open http://localhost:8214/ui/ and press **Run all steps** (about 5 seconds), or `make bootstrap demo`.
Demo tokens (local only): `club-coach-demo`, `club-analyst-demo`, `club-viewer-demo`. Run `make reset` before a second demo run.

## The demo, step by step

1. An invented league: 8 teams, rosters, 80 games of possession logs (15,360 possessions with the play, the situation, the defending lineup and the points), and the tracking record of our next opponent's latest match: 12,710 frames of ten players and the ball at 10 frames a second, no labels.
2. The match file is registered (its checksum must match the tracking held for the game), cut into 96 possessions at dead balls, and each play is named from its geometry: 89 of 96 right against the hidden log (92.7%; always guessing the commonest play would get 30%).
3. Prairie with the clock running down, 518 possessions: pick-and-roll 37% (95%: 33–41%, lift 1.5x), isolation 32%, the generator's hidden shares 38% and 32%. Clips for "Prairie late clock pick and roll": 190 possessions, 7 with video, each with its frame range.
4. Two of our lineups against Prairie, 2,000 simulated games each: lineup 0 allows 87.5 points (73–102), lineup 3 allows 65.7 (52–80); an 8% chance lineup 0 allows fewer. Each lineup's estimated points allowed per play is shown with the raw figure and the hidden truth.
5. An analyst marks possession 3, named an isolation, as a pick-and-roll (the screener popped out). The correction is kept for retraining and the mid-clock counts move by one.
6. The scouting report: lead play per situation with interval, lift and confidence; lineup 3 favoured by 22.7 points per 100; three clips per section; what the report cannot tell you.
7. The audit log.

## Architecture

```mermaid
flowchart LR
  UI[Web UI] --> API
  subgraph API[FastAPI monolith]
    VI[video-ingestion<br/>register, checksum]
    EV[event-service<br/>possessions from tracks]
    TD[tendency-service]
    CL[clip-service]
    SM[simulation-service<br/>Monte Carlo]
    AN[annotation loop]
    RP[report-service]
  end
  subgraph W[worker]
    LD[league load]
    AZ[game analysis]
  end
  API -->|tenant tx, RLS| PG[(PostgreSQL 16)]
  W --> PG
```

| Piece | How it works |
|---|---|
| Simulator (`so/world.py`) | Each team has hidden play-calling probabilities for early, mid and late clock; each defensive five-man unit has a hidden points-allowed figure per play. A possession draws a situation, a play, a lineup and points. Tracking for a possession is drawn to the play's signature (a screen and roll, a drive against spread teammates, the ball at the post, a pass to a shooter, a run from the back court) with noise, and one time in seven a screen pops or the pass comes early. |
| Play recognition | Dead-ball segmentation (the ball still at midcourt), then rules on the geometry: back-court start, share of frames with the ball near the basket, a teammate within 1.6 m of the handler who then goes to the basket, a change of handler before a shot from range. Rules, not a learned model; the evidence is stored with each event. |
| Tendencies | Shares with Wilson 95% intervals, points per possession, and lift against the team's overall habit; stored as tactical patterns. Corrected events count at once. |
| Lineup estimates | Points allowed per (lineup, play), shrunk toward the lineup's average and the league's for that play (25 and 40 pseudo-possessions); raw plus-minus beside it. |
| Simulation | Monte Carlo: situation, then the opponent's play, then points with the mean the lineup allows; the scoring step has the generator's shape, which is the best case. |
| Platform | Row-level security per club, Postgres job queue, Idempotency-Key replay, hash-chained audit log, `/metrics`. |

## Data model

`migrations/002_sports.sql` follows the blueprint (teams, players, games, video_assets, events, tracks, tactical_patterns); additions
are marked `(+)`: leagues, lineups, annotations (the correction loop), simulations, and on each event its source (log, tracking, analyst).

## API

| Method | Endpoint | Purpose |
|---|---|---|
| POST | `/v1/videos` | Register a match file; the checksum must match the tracking held |
| POST | `/v1/games/{id}/analyze` | 202 + job: possessions and plays from tracking |
| GET | `/v1/games/{id}/events` | The possessions with evidence and frame ranges |
| GET | `/v1/opponents/{team}/tendencies?situation=` | Shares with intervals, points, lift |
| POST | `/v1/simulations/lineup` | Points allowed by lineup, Monte Carlo |
| GET | `/v1/clips/search?query=` | Possessions matching plain words, with clip ranges |
| PATCH | `/v1/annotations/{event}` | Correct a play label |
| GET | `/v1/reports/scout?opponent=` | (+) The pre-game report, JSON and text |
| POST | `/v1/league:load` | (+) 202 + job: load a synthetic league |

Contract: [`docs/openapi.json`](docs/openapi.json).

## Measured

[`docs/evaluation.md`](docs/evaluation.md) (`python -m so.evaluate`, three leagues the demo never uses) and
[`docs/performance.md`](docs/performance.md).

| Component | Result | Baseline |
|---|---|---|
| Possessions found by segmentation | all, in 12 of 12 games | |
| Plays named correctly, 12 games | 92.4% (worst game 87.5%) | commonest play: 35.7% |
| Tendency share error, by situation | 1.7 points | ignoring the situation: 6.5 points |
| Hidden share inside the 95% interval | 93.1% | 95% would be perfect |
| Lineup points-allowed per play, error vs truth | 0.09 to 0.13 | raw plus-minus: 0.14 to 0.18 |
| Held-out game score, error in points | 8.1 | raw plus-minus: 8.1 |

Three things these numbers say plainly. The play rules only ever confuse the two cases the generator built to confuse them, so
their accuracy describes the generator, not video. The tendencies are the reliable part, because 2,000 possessions is a lot of
data for five shares. And no lineup method predicts a game's score better than about 8 points, because a game's score is mostly
chance; the shrunk estimates are closer to the hidden truth, which is what a coach can act on.

## The hardest tradeoff

The first segmenter required the ball to be still at midcourt. The first frame of every dead ball is the ball jumping there, so
the possession was cut one frame late, and that one frame put the ball at midcourt with the nearest player a stranger: the rules
read a pass and a shot from range, and named 21 isolations spot-ups. Accuracy was 42%. The fix was to define a dead ball by where
the ball is, not how fast it moves. The lesson for the real thing is the same: play recognition is only as good as the segmentation
under it, and a one-frame error at the boundary is enough to change the answer.

## Threat model (summary)

| Threat | Mitigation here | Gap |
|---|---|---|
| A match file registered against the wrong game | The checksum must match the tracking held for that game | The tracking itself is trusted |
| Silent label changes | A correction keeps the old and new label, the author and a note, and marks the event; the audit chain records it | No review of corrections |
| Over-reading a tendency | Every share carries an interval and a lift; the report names a confidence per situation and a section on what it cannot say | |
| One club seeing another's data | Row-level security on every table; tested through the API and directly in the database | |

## Not built, and why

- **Video, detection, tracking and homography** (YOLO, ByteTrack): the tracks arrive already in court coordinates from the generator. The service also rebuilds the league from the generator's seed for the truth checks.
- **Temporal action recognition**: plays are named by rules on geometry, which is what a 10 fps, 11-track record supports.
- **Hierarchical Bayesian lineup models**: two-level shrinkage with fixed pseudo-counts stands in.
- **A real court for clips**: a clip is a frame range in the match file, not a snippet of video.
- **Retraining**: corrections are kept and counted; nothing is retrained, because nothing is learned.
- **Kafka, Redis, OpenTelemetry, Grafana, MLflow, Terraform, CI, SSO, a Next.js front end**: not needed to prove the slice; no cloud account used.

## Commercial sketch

Buyer: professional and collegiate teams and sports analytics firms. Pricing shape from the blueprint: a team/season licence with
analyst seats and video-processing usage.

## Layout

```
core/        platform kit: db + RLS, jobs, audit chain, HTTP, scenario runner, load test
so/          world (league, possessions, tracking), engine (segmentation, rules, tendencies, lineups, simulation), api, seed, evaluate
migrations/  forward-only SQL          web/   UI, scenario.json, demo.json (recorded run)
tests/       13 tests                  docs/  evaluation.md, performance.md, openapi.json
```

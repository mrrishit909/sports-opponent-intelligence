# Performance

Docker stack (one uvicorn process, one worker, Postgres 16) after the demo: 15,456 events, 139,810 track rows.
Reproduce with `make demo`, then `make load-test`.

## Reads: a team's late-clock tendencies, a clip search, the scouting report, in rotation, closed loop, 10 s per level

| Concurrency | Requests | Throughput | p50 | p95 | p99 | Errors |
|---|---|---|---|---|---|---|
| 1 | 887 | 88.6 req/s | 13.6 ms | 16.0 ms | 24.9 ms | 0.00% |
| 8 | 1160 | 115.1 req/s | 68.2 ms | 100.5 ms | 116.5 ms | 0.00% |
| 32 | 915 | 89.2 req/s | 283.7 ms | 355.3 ms | 417.6 ms | 0.00% |

Target from the blueprint: p95 under 500 ms for reads: met. Each of these reads loads a team's 2,000 possessions and recomputes;
tactical_patterns already holds the results and would serve them.

## Compute (in-process, one core)

| Work | Time |
|---|---|
| Generate the league: 80 games, 15,360 possessions | 0.2 s |
| One match's tracking: 96 possessions, 12,710 frames | 0.1 s |
| Load tracks through COPY (139,810 rows) | about 2 s |
| Segment and name 96 possessions | 0.2 s |
| Simulate 2,000 games of 96 possessions for one lineup | about 1 s |
| Evaluation: three leagues | about 5 s |

Not measured: video. The blueprint's scale (full seasons of 25 fps tracking for a whole league) is beyond this slice.

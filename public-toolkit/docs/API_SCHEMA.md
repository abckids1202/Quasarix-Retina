# Staged API schema

The local API retains the V1.1 routes and response shapes.

| Route | Purpose |
| --- | --- |
| GET /api/health | Model readiness and pinned checksum |
| GET /api/build | Source and UI fingerprints |
| POST /api/validate | Multipart files, optional labels CSV and role; preflight only |
| POST /api/runs/{id}/start | Start a validated run after protection checks |
| POST /api/runs/{id}/resume | Resume a stopped run with unchanged model and protection |
| POST /api/runs/{id}/cancel | Request cancellation |
| GET /api/runs/{id} | Read local run state |
| GET /api/runs/{id}/export | Completed report or explicit preflight/partial snapshot |
| DELETE /api/runs/{id}?confirm={id} | Delete a stopped local run after confirmation |

The public Benchmark Lab has no API. Its CSV columns are described in the
README. Schema `quasarix-evaluation/1.2` records input SHA-256, declared role,
model metadata, threshold, seed, counts, metrics, integrity checks and intervals.
Undefined values are null. Model comparison requires aligned scores for every
labeled row. Group intervals are unavailable when grouping is incomplete.

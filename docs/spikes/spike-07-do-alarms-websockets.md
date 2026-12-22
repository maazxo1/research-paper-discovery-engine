# Spike 07: Durable Object alarms + WebSocket hibernation on Workers Free

- **Date:** 2026-12-22 · **Status:** Done (remote, Workers Free). Assumption holds; no design change.
- **Question:** Can DeepSearchDO ([03](../03-architecture.md) §5, [06](../06-search-ranking.md) §8) run as an alarm-driven state machine on the free plan, with state in DO SQLite and progress pushed over hibernatable WebSockets?
- **Code:** [`tools/spike-do/`](../../tools/spike-do/) (throwaway Worker `rpde-spike-do`: `RunDO` with SQLite storage, alarms and `ctx.acceptWebSocket`; `client.mjs` drives it).
- **Method:** the client opens a WebSocket, starts a 4-step run with alarms **20 s apart** (long enough for the object to be evicted), sends one message mid-run while the object is idle, and then reads the server-side step log. The object's constructor timestamp shows when it was re-created.

## Results
| Check | Result |
|---|---|
| SQLite-backed DO class (`new_sqlite_classes`) deploys on Free | ✅ |
| Alarm chain: each alarm sets the next | ✅ 4/4 steps ran |
| Alarm punctuality (fired − scheduled) | **0–1 ms** |
| Object hibernates between steps | ✅ re-constructed at every step (new constructor time each step) |
| WebSocket survives hibernation | ✅ 1 socket visible to the object at every step; all 4 pushes delivered at +21 s, +41 s, +61 s, +81 s |
| Message to a hibernated object wakes it | ✅ `webSocketMessage` ran on a fresh instance and replied |
| State survives eviction | ✅ step counter and log kept in DO SQLite |

## Findings
1. ✅ The DeepSearchDO design works as specified on the free plan: alarms drive one short invocation per step, the object sleeps between LLM calls (no duration billed while hibernated), and clients keep a live progress stream.
2. **Rule confirmed:** all run state must live in DO SQLite, never in instance fields. The object was rebuilt at every step, so in-memory state would have been lost. This is already in [13](../13-engineering-standards.md) (Worker rules); the spike shows why.
3. Budget note: each step is one DO request plus one alarm. A Deep run of ~10 steps uses ~20 of the 100k/day DO requests, which is negligible.

Spike cost: a few dozen DO requests.

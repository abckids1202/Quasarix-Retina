# Backend security and recovery

The staged API is for one local operator. `run_private.py` binds only to
127.0.0.1:8124 and disables access logging. Do not expose it through a proxy or
tunnel. It has no multi-user authentication or ownership isolation.

The copied admission layer requires a pinned non-test index, checks reserved
identifiers and hashes when configured, and fails closed if protection is
unavailable. The server validates file types, dimensions, decoded pixels,
request sizes and CSV structure. It strips image metadata before storage.
Completed exports include denominators and model fingerprints. Incomplete
exports withhold performance metrics.

The stage uses one worker slot, idempotent start/resume while running, a
serialized cancel/delete control path and atomic JSON replacement. SQLite
indexes run state transactionally; JSON remains the recovery authority.
Startup rebuilds the index and marks running records interrupted without
automatically restarting inference. A crash between JSON and index writes
can leave a stale index until rebuild.

Image storage has a 5 GiB stage budget and existing runs are never
automatically deleted. Delete only through the confirmed local run endpoint
after review. Operation logs rotate at 1 MiB with three backups and contain
fixed event names only. Keep the runtime directory on a protected local disk.
Back it up before migrating. To roll back, stop the staged server and resume
the untouched V1.1 service. Do not copy stage runtime over production runs.

The stage is not a hardened internet service. OS permissions, encryption,
retention policy and external dependency vulnerability review require operator
controls. No real external medical data is sent by the public lab.

The [direct dependency OSV query](dependency-audit.json) flagged Pillow 13.0.0
with [GHSA-rr9w-vmjp-9cg9](https://osv.dev/vulnerability/GHSA-rr9w-vmjp-9cg9).
The advisory concerns ImageMath integer division/modulo. The staged code does
not directly invoke ImageMath. This is a limited reachability observation,
not a security clearance. No fixed version was listed in the queried affected
range. Review the advisory and test a patched dependency in an isolated
environment before promoting the private backend. No installed packages were
changed. Transitive dependencies and OS packages remain unreviewed.

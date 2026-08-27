"""
Production entrypoint for the dashboard.

    gunicorn --workers 1 --threads 8 --bind 0.0.0.0:8080 wsgi:application

`app.run()` is Flask's development server and is not meant to face traffic.
But swapping in a WSGI server needs two things this module exists to supply.

**The model must be loaded.** gunicorn imports `app:app` and serves it; it
never calls `main()`, which is where the model was loaded. Measured before
this file existed: the dashboard booted, rendered the UI, answered /api/stats
with 200, and rejected every observation with 503 "model not loaded". It looks
alive and records nothing, which is the worst way for this to fail.

**There must be exactly one worker process.** The collector's window lives in
module-level state — `feature_assembler`, `classified_queue`,
`all_connections`. gunicorn's workers are separate *processes* with separate
memory, so two workers means two windows: sixty connections to one host split
between them and each reports dst_host_count=30, while the same_src_port rate
doubles on the halved denominator. That is findings.md section 14 exactly,
reintroduced by the web server rather than by the code that section fixed.

Threads are the escape: `--threads N` shares one address space, so the window
stays single-owned. It is also what the SSE endpoint needs, since /stream
holds a connection open for as long as a dashboard is watching and would
otherwise occupy a whole worker.

The same reasoning rules out Cloud Run's autoscaling, which is N processes on
N machines. Deploy this on one instance, or accept fragmented windows.

The gateway has no such constraint — it holds no window — so it is served
directly as `gateway:app`.
"""

import app

app.initialise()

application = app.app

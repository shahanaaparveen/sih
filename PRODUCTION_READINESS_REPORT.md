# Aero3D production-readiness report

**Status: not production-ready. No service was deployed or exposed.** This report covers repository changes and local verification only. Supabase production credentials and hosting projects were not available.

## Phase 1 — Durable background jobs

- Upload now saves the input and returns HTTP `202` with a durable job ID; reconstruction runs in the worker process.
- Added Supabase PostgreSQL project/job schema and `aero3d_claim_job`, using row locking with `SKIP LOCKED` for atomic claiming. Jobs track progress, attempts, lease heartbeat, retry/backoff, terminal failure, cancellation, and stale-worker recovery.
- Added a separate Render Background Worker in `render.yaml`. Video reconstruction and Stage 04 continue to call the existing processing pipeline.
- Replaced browser-relative API requests with a configurable backend base URL so Vercel-built clients can call the Render Web Service.
- Added a SQLite-backed local development queue and tests for concurrent claiming, retries, and worker recovery. Supabase SQL execution and multi-worker behavior against a live PostgreSQL project remain unverified.

## Phase 2 — Authentication and private data

- Added Supabase sign-in/sign-up UI and server-side JWT signature, issuer, audience, expiry, and subject checks. API project and job lookups are owner-scoped.
- Added private Supabase Storage adapters for video and result objects, resumable upload support for larger files, owner-checked signed result URLs, and local restoration of referenced artifacts.
- Service credentials are backend-only configuration; frontend build output uses only public Supabase settings. No service-role credential was provided, printed, or committed.
- Automated tests cover JWT claim rejection, API auth gating, project ownership, path traversal rejection, and mocked private upload/download/signed URL behavior.
- A live Supabase login, cross-user denial, Storage round trip, signed URL fetch, and Postgres job test could not be run without a Supabase project and dashboard-managed secrets.

## Phase 3 — Project restoration

- Project metadata and artifact references are written to the project repository; project selection restores referenced objects and metadata. Local generated artifacts update the owning project record.
- A fresh API process using the current backend source and the same local data volume listed four projects and reopened the completed drone project. The restored response included the filename, 606 frames, 83 keyframes, and trajectory data.
- This restart check used local SQLite and the local filesystem. It does not verify recovery from Supabase PostgreSQL/Storage after a Render restart. The local project had one recorded remote artifact reference; full artifact hydration from a live private bucket remains unverified.

## Phase 4 — Automated checks and container

- Installed the backend requirements into `.venv`, including PyTorch CPU, TorchVision CPU, pycolmap, Open3D, Supabase, and resumable upload support.
- `python -m unittest discover -s backend/tests -v`: **57 passed**.
- `python -m compileall -q backend`: passed.
- JavaScript syntax checks for `app.js`, `stage04.js`, `api.js`, `auth.js`, and `runtime-config.js`: passed.
- `npm run build`: passed with placeholder public build settings. This checks static packaging, not connection to a live Render API or Supabase project.
- `git diff --check`: passed (Git reported only a line-ending normalization warning for `assets/js/app.js`).
- Built the actual Docker production image `aero3d-local:cpu-vision` (about **5.61 GB**). The image's CPU PyTorch/TorchVision pair imported successfully, TorchVision NMS ran, and Transformers depth-model classes imported.
- Started the image as API and worker containers. `GET /api/health` returned `ONLINE`; `GET /api/ready` returned `READY`, with FFmpeg, COLMAP, pycolmap, Torch, and Open3D detected. These checks used development SQLite and local storage; health/readiness do not prove production Supabase readiness.
- Live Supabase Storage upload/download tests could not run. The automated adapter tests used a mocked Storage client.

## Phase 5 — Real-video end-to-end reconstruction

- Ran an actual short drone clip from [Wikimedia Commons, “Notre Dame des Oubiels drone.webm”](https://commons.wikimedia.org/wiki/File:Notre_Dame_des_Oubiels_drone.webm), released under CC0. The 20.2-second, 853×480 WebM was converted with FFmpeg to MP4 for upload.
- Upload returned HTTP `202` and a job ID. The separate worker completed video processing and Stage 04; this was not a mock result.
- Measured reconstruction output: 606 source frames; 83 final keyframes; COLMAP registered 84/84 images and produced 27,828 sparse points; mean reprojection error was 0.4022 px; held-out depth relative error was 0.0792; Stage 04 verdict was `good` and runtime was 651.6 seconds.
- Dense reconstruction produced 71,166 points. Confidence analysis measured mean views 14.95, mean confidence 0.9976, and a well-observed fraction of 0.9984. The mesh contained 154,462 vertices and 308,409 triangles; OBJ and GLB exports were generated.
- The coordinate scale is COLMAP arbitrary scale; no metric scale, GPS, georeferencing, or accuracy was inferred. These are measurements from this clip and local run, not a production capacity benchmark.
- The first Docker dependency combination used a CUDA-linked TorchVision wheel and Stage 04 failed. The Dockerfile was corrected to install and verify the CPU TorchVision wheel. The final image passed dependency checks; the successful full Stage 04 run used the same CPU wheel manually applied to the already-running local worker container.

## Failed checks and remaining blockers

- The initial Stage 04 attempts failed because TorchVision lacked the required CPU-compatible NMS operator. The Dockerfile was corrected; the final CPU image passed the NMS/import check and the real reconstruction subsequently completed.
- No live Supabase project, Auth user, service credential, Render service, or Vercel project was available. Production JWT key-mode behavior, PostgreSQL claiming/recovery, private bucket upload/download, signed URL retrieval, and Supabase-backed project restoration remain unverified.
- No production secrets were configured, and no deployment was attempted.
- Legacy frame/pipeline routes still use process-local active-project state; owner checks prevent cross-user access, but simultaneous active projects may receive HTTP `409`. Load and multi-user concurrency testing remains before production.
- The local Docker readiness result reported SQLite and local storage (`durable: false`). It must not be treated as a production-ready result.
- The production image is about 5.61 GB and the measured Stage 04 run took about 10.9 minutes on the local test environment. Render plan memory, disk/cache behavior, worker time limits, and operational cost need validation before production workload sizing.

## Exact manual setup still required

1. Create a Supabase project. In its SQL Editor, run [`supabase/schema.sql`](supabase/schema.sql); verify tables, the atomic claim function, and private `aero3d-videos` and `aero3d-results` buckets exist.
2. Enable Supabase Email Auth, configure the production and preview site/redirect URLs, and create a test user. Obtain the project URL and public anon/publishable key.
3. In the Render dashboard, create the Web Service and Background Worker from `render.yaml` (or create equivalent Docker services). Set backend-only `SUPABASE_URL`, `SUPABASE_SERVICE_ROLE_KEY`, and the supported JWT verification secret/JWKS configuration; set `USE_SUPABASE=true`, `AUTH_REQUIRED=true`, and `ENVIRONMENT=production` on both services. Set exact Vercel origins in `CORS_ORIGINS`. Keep server credentials out of Vercel, Git, and chat.
4. In Vercel, set build command `npm run build`, output `dist`, `AERO3D_API_BASE_URL` to the Render Web Service URL, plus `SUPABASE_URL` and the public anon/publishable key. Never add the service-role/secret key to frontend settings.
5. Before any release, run authenticated upload → job polling → worker restart recovery → project reopen → private artifact download using Supabase-backed data. Verify unauthenticated rejection and cross-account denial. Confirm deployed `/api/health` and `/api/ready` against Supabase and test concurrent jobs and an appropriately sized Render worker.

See [`DEPLOYMENT.md`](DEPLOYMENT.md) for platform configuration and official documentation links. Keep deployment paused until the live Supabase checks above pass and the production workload plan is validated.

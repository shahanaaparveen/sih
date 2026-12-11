# Aero3D deployment and setup guide

**Deployment is intentionally paused.** The app now has a persistent job queue, a separate worker process, Supabase Auth verification, owner-scoped project records, private Storage adapters, and a static Vercel build. Live Supabase/Render/Vercel connectivity and production end-to-end verification are not complete. See [PRODUCTION_READINESS_REPORT.md](PRODUCTION_READINESS_REPORT.md) for the measured results and blockers.

## Architecture

- Vercel builds `dist/` from `npm run build`; browser API calls use the HTTPS Render URL in `AERO3D_API_BASE_URL`.
- Render runs the FastAPI Docker web service and a separate Docker Background Worker from `render.yaml`.
- Supabase PostgreSQL stores projects and durable jobs. `aero3d_claim_job` claims work atomically with `FOR UPDATE SKIP LOCKED`, leases, retries, and stale-worker recovery.
- Supabase Auth signs in users. The API validates Supabase JWT claims and scopes project/job reads and writes by the token subject.
- `aero3d-videos` and `aero3d-results` are private Supabase Storage buckets. The server key stays in Render environment settings; the frontend receives only the public anon/publishable key.
- The backend's `SUPABASE_SERVICE_ROLE_KEY` setting expects the new Supabase **secret API key** for current projects. A legacy `service_role` JWT is also accepted. `supabase-py` is pinned to 2.34.1; that SDK version defaults to putting its key in both `apikey` and `Authorization: Bearer`. The server client adapter removes the bearer header for opaque new keys, while retaining it for legacy `service_role` JWTs. Raw Storage downloads and TUS uploads use the same key-aware header policy.

## Manual setup (before any deployment)

1. Create a Supabase project. In **SQL Editor**, run [`supabase/schema.sql`](supabase/schema.sql). Verify both buckets are private and the `aero3d_projects` and `aero3d_jobs` tables plus `aero3d_claim_job` function exist.
2. In **Authentication → URL Configuration**, set the production and preview site URLs and allowed redirect URLs. In **Authentication → Providers**, enable Email. Create a test user; do not disable email confirmation for production.
3. In **Project Settings → API Keys**, copy the project URL and the public **publishable** key for Vercel. Set Vercel's `SUPABASE_PUBLISHABLE_KEY` to that value. The frontend build also accepts the legacy environment name `SUPABASE_ANON_KEY`; if used, it must contain the publishable key or a legacy `anon` JWT. Never put a secret API key or legacy `service_role` JWT in either frontend variable. Copy the server-only **secret API key** for Render and place it in the existing backend variable `SUPABASE_SERVICE_ROLE_KEY`; that variable also accepts a legacy `service_role` JWT during migration. The backend uses only that server-side variable. Supabase projects using asymmetric ES256 or RS256 access tokens do not need `SUPABASE_JWT_SECRET`: the API verifies incoming user JWTs with the project's JWKS endpoint. Set `SUPABASE_JWT_SECRET` manually on the Render Web Service only if the project is explicitly configured to issue legacy HS256 access tokens. Never add a placeholder secret or put server credentials in Vercel, source control, or chat.
4. In Render, create services from the repository Blueprint (`render.yaml`) or create both services manually. Configure the Web Service as a Docker service with health path `/api/ready`; configure the second service as a Background Worker with command `python worker.py`. Do not expose the worker publicly.
5. Set `SUPABASE_URL`, `SUPABASE_SERVICE_ROLE_KEY` (new secret API key preferred; legacy `service_role` JWT also supported), `USE_SUPABASE=true`, and `ENVIRONMENT=production` in both Render services; set `AUTH_REQUIRED=true` and `CORS_ORIGINS` (a JSON array of exact Vercel production and preview origins) on the Web Service. Do not configure the publishable key on Render. `SUPABASE_JWT_SECRET` is not a Blueprint requirement. Add it manually to the Web Service only when using legacy HS256 access tokens; leave it unset for ES256/RS256 JWKS verification. Keep bucket names `aero3d-videos` and `aero3d-results`; keep `JOB_MAX_ATTEMPTS=3` and `JOB_LEASE_SECONDS=180` unless load testing supports a change.
6. In Vercel, set root directory `.`, framework **Other**, build command `npm run build`, output `dist`. Set build variables `AERO3D_API_BASE_URL=https://<render-web-service>.onrender.com`, `SUPABASE_URL`, and `SUPABASE_PUBLISHABLE_KEY` (or legacy `SUPABASE_ANON_KEY`). The key here must be publishable/legacy anon only; the build rejects new secret keys and legacy `service_role` JWTs. Rebuild after changing them.
7. Before public release, test account creation/sign-in, unauthenticated API rejection, cross-account project denial, private bucket access, upload/download, worker restart recovery, signed result URLs, and project reopening with a real clip. Confirm `GET /api/health` and `GET /api/ready` from the deployed web service. Do not treat a development-mode local readiness check as production proof.

## Local verification

Install the listed Python requirements. On CPU-only systems, install CPU PyTorch first, install `backend/requirements.txt`, then reinstall TorchVision from `https://download.pytorch.org/whl/cpu` (the Dockerfile pins that CPU wheel explicitly). Run `python -m unittest discover -s backend/tests -v`, and build the static frontend with the three public build variables above. Build and run `Dockerfile` to test the actual runtime image. A local SQLite queue supports development only; production refuses to start without Supabase configured.

Render filesystems are ephemeral unless a paid persistent disk is attached. Aero3D uses Supabase Storage as the canonical source of inputs and outputs; local files are worker cache. Full reconstructions require adequate CPU/RAM and should be load-tested against the chosen Render plan before handling user data.

## Platform references

- [Vercel project configuration](https://vercel.com/docs/project-configuration/vercel-json)
- [Render web services](https://render.com/docs/web-services)
- [Render Background Workers](https://render.com/docs/background-workers)
- [Render persistent disks](https://render.com/docs/disks)
- [Render FastAPI deployment](https://render.com/docs/deploy-fastapi)
- [Supabase Storage](https://supabase.com/docs/guides/storage)
- [Supabase API keys](https://supabase.com/docs/guides/getting-started/api-keys)

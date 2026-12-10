-- Aero3D persistence schema. Apply in Supabase SQL Editor before starting Render.
-- The backend uses its server-side service key; anon/authenticated roles receive no table
-- or object policies. This is defense in depth, not user authentication for the Aero3D API.
create table if not exists public.aero3d_documents (
  id text primary key,
  collection text not null,
  created_at timestamptz not null default now(),
  data jsonb not null default '{}'::jsonb
);
create index if not exists aero3d_documents_collection_created_idx
  on public.aero3d_documents (collection, created_at desc);
create index if not exists aero3d_documents_project_id_idx
  on public.aero3d_documents ((data->>'project_id'));
alter table public.aero3d_documents enable row level security;

create table if not exists public.aero3d_projects (
  id uuid primary key,
  owner_id uuid not null references auth.users(id) on delete cascade,
  filename text not null,
  status text not null default 'QUEUED',
  data jsonb not null default '{}'::jsonb,
  artifacts jsonb not null default '[]'::jsonb,
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now()
);
create index if not exists aero3d_projects_owner_updated_idx
  on public.aero3d_projects (owner_id, updated_at desc);
alter table public.aero3d_projects enable row level security;

create table if not exists public.aero3d_jobs (
  id uuid primary key,
  project_id uuid not null references public.aero3d_projects(id) on delete cascade,
  owner_id uuid not null references auth.users(id) on delete cascade,
  job_type text not null,
  status text not null check (status in ('QUEUED','UPLOADING','PROCESSING','COMPLETED','FAILED','CANCELLED')),
  stage text not null default 'queued',
  progress jsonb not null default '{}'::jsonb,
  attempts integer not null default 0,
  max_attempts integer not null default 3,
  available_at timestamptz not null default now(),
  lease_expires_at timestamptz,
  worker_id text,
  input_bucket text,
  input_path text,
  params jsonb not null default '{}'::jsonb,
  result jsonb,
  error text,
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now()
);
create index if not exists aero3d_jobs_claim_idx
  on public.aero3d_jobs (status, available_at, created_at);
create index if not exists aero3d_jobs_owner_created_idx
  on public.aero3d_jobs (owner_id, created_at desc);
alter table public.aero3d_jobs enable row level security;

create or replace function public.aero3d_claim_job(p_worker_id text, p_lease_seconds integer default 180)
returns setof public.aero3d_jobs
language plpgsql
security definer
set search_path = public
as $$
declare claimed public.aero3d_jobs;
begin
  update public.aero3d_jobs
     set status = 'FAILED', worker_id = null, lease_expires_at = null,
         stage = 'worker_lease_expired_max_attempts', error = coalesce(error, 'Worker lease expired after maximum attempts.'), updated_at = now()
   where status = 'PROCESSING' and lease_expires_at < now() and attempts >= max_attempts;

  update public.aero3d_jobs
     set status = 'QUEUED', worker_id = null, lease_expires_at = null,
         available_at = now(), stage = 'recovered_after_worker_lease_expired', updated_at = now()
   where status = 'PROCESSING' and lease_expires_at < now();

  select * into claimed
    from public.aero3d_jobs
   where status = 'QUEUED' and available_at <= now() and attempts < max_attempts
   order by created_at
   for update skip locked
   limit 1;

  if not found then return; end if;

  update public.aero3d_jobs
     set status = 'PROCESSING', worker_id = p_worker_id,
         attempts = attempts + 1,
         lease_expires_at = now() + make_interval(secs => p_lease_seconds),
         stage = 'starting', updated_at = now()
   where id = claimed.id
   returning * into claimed;
  return next claimed;
end;
$$;
revoke all on function public.aero3d_claim_job(text, integer) from public, anon, authenticated;
grant execute on function public.aero3d_claim_job(text, integer) to service_role;

grant all on public.aero3d_jobs, public.aero3d_projects, public.aero3d_documents to service_role;

insert into storage.buckets (id, name, public, file_size_limit)
values ('aero3d-videos', 'aero3d-videos', false, 536870912),
       ('aero3d-results', 'aero3d-results', false, 536870912)
on conflict (id) do update set public = false;

-- No anon/authenticated policies are created for these buckets. Backend service credentials
-- access objects; Storage signed URLs provide short-lived read access when issued server-side.

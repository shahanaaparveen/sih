import { cp, mkdir, writeFile, rm } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const out = path.join(root, 'dist');
const apiBase = (process.env.AERO3D_API_BASE_URL || '').trim().replace(/\/+$/, '');
if (!apiBase || !/^https:\/\//i.test(apiBase)) {
  throw new Error('AERO3D_API_BASE_URL must be set to the HTTPS Render API URL for production builds.');
}
const supabaseUrl = (process.env.SUPABASE_URL || '').trim().replace(/\/+$/, '');
const supabaseKey = (process.env.SUPABASE_ANON_KEY || process.env.SUPABASE_PUBLISHABLE_KEY || '').trim();
if (!supabaseUrl || !supabaseKey) {
  throw new Error('SUPABASE_URL and SUPABASE_ANON_KEY (or SUPABASE_PUBLISHABLE_KEY) are required for production auth builds.');
}
const legacyClaims = supabaseKey.split('.')[1];
let isLegacyServiceRoleJwt = false;
if (supabaseKey.split('.').length === 3 && legacyClaims) {
  try {
    isLegacyServiceRoleJwt = JSON.parse(Buffer.from(legacyClaims, 'base64url').toString('utf8')).role === 'service_role';
  } catch {
    // Malformed legacy tokens are handled by Supabase Auth; do not echo the value.
  }
}
if (supabaseKey.startsWith('sb_secret_') || isLegacyServiceRoleJwt) {
  throw new Error('The frontend build requires a publishable/anon key; secret and service_role keys are server-only.');
}

await rm(out, { recursive: true, force: true });
await mkdir(out, { recursive: true });
await cp(path.join(root, 'assets'), path.join(out, 'assets'), { recursive: true });
await cp(path.join(root, 'index.html'), path.join(out, 'index.html'));
await writeFile(path.join(out, 'assets/js/runtime-config.js'), `window.AERO3D_CONFIG = Object.freeze({ apiBaseUrl: ${JSON.stringify(apiBase)}, supabaseUrl: ${JSON.stringify(supabaseUrl)}, supabaseAnonKey: ${JSON.stringify(supabaseKey)} });\n`, 'utf8');
console.log(`Built static frontend into dist (API: ${apiBase})`);

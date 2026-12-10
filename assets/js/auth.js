/* Supabase Auth gate. The publishable/anon key is public; the service key never ships here. */
(function (global) {
  'use strict';
  const config = global.AERO3D_CONFIG || {};
  let client = null;
  let session = null;
  let resolving;
  let mode = 'signin';

  const gate = document.getElementById('authGate');
  const form = document.getElementById('authForm');
  const message = document.getElementById('authMessage');
  const submit = document.getElementById('authSubmit');

  function showMessage(text, error) {
    if (!message) return;
    message.textContent = text || '';
    message.style.color = error ? '#b42318' : '';
  }

  function applySession(next) {
    const previous = localStorage.getItem('aero3d.authUserId');
    const userId = next && next.user ? next.user.id : null;
    if (previous && previous !== userId) {
      localStorage.removeItem('aero3d.activeProjectId');
      localStorage.removeItem('aero3d.activeProjectSlug');
    }
    if (userId) localStorage.setItem('aero3d.authUserId', userId);
    else localStorage.removeItem('aero3d.authUserId');
    session = next || null;
    const authenticated = !config.supabaseUrl && !config.supabaseAnonKey &&
      ['localhost', '127.0.0.1'].includes(location.hostname) ? true : !!session;
    document.body.classList.add('auth-ready');
    document.body.classList.toggle('authenticated', authenticated);
    if (gate) gate.hidden = authenticated;
    global.dispatchEvent(new CustomEvent('aero3d:auth', { detail: { userId, authenticated } }));
  }

  async function initialize() {
    if (!config.supabaseUrl && !config.supabaseAnonKey && ['localhost', '127.0.0.1'].includes(location.hostname)) {
      applySession(null);
      return;
    }
    if (!config.supabaseUrl || !config.supabaseAnonKey || !global.supabase || !global.supabase.createClient) {
      document.body.classList.add('auth-ready');
      if (gate) gate.hidden = false;
      showMessage('Authentication configuration is missing. Contact the site administrator.', true);
      return;
    }
    client = global.supabase.createClient(config.supabaseUrl, config.supabaseAnonKey, {
      auth: { persistSession: true, autoRefreshToken: true, detectSessionInUrl: true }
    });
    const { data, error } = await client.auth.getSession();
    if (error) showMessage('Could not restore your sign-in session.', true);
    applySession(data && data.session);
    client.auth.onAuthStateChange((_event, next) => applySession(next));
  }

  resolving = initialize();
  global.AeroAuth = {
    ready: resolving,
    get session() { return session; },
    get userId() { return session && session.user ? session.user.id : null; },
    async signIn(email, password) { return client.auth.signInWithPassword({ email, password }); },
    async signUp(email, password) { return client.auth.signUp({ email, password }); },
    async signOut() { return client ? client.auth.signOut() : { error: null }; }
  };

  if (form) form.addEventListener('submit', async (event) => {
    event.preventDefault();
    showMessage('');
    submit.disabled = true;
    const email = document.getElementById('authEmail').value.trim();
    const password = document.getElementById('authPassword').value;
    const result = mode === 'signup' ? await global.AeroAuth.signUp(email, password) : await global.AeroAuth.signIn(email, password);
    submit.disabled = false;
    if (result.error) return showMessage(result.error.message, true);
    if (mode === 'signup' && !(result.data && result.data.session)) showMessage('Check your email to confirm the account, then sign in.');
    else showMessage('Signed in.');
  });

  document.getElementById('authSignUp')?.addEventListener('click', () => {
    mode = mode === 'signin' ? 'signup' : 'signin';
    submit.textContent = mode === 'signup' ? 'Create account' : 'Sign in';
    document.getElementById('authSignUp').textContent = mode === 'signup' ? 'Back to sign in' : 'Create account';
    document.getElementById('authPassword').autocomplete = mode === 'signup' ? 'new-password' : 'current-password';
  });
  document.getElementById('authSignOut')?.addEventListener('click', async () => {
    const result = await global.AeroAuth.signOut();
    if (result.error) showMessage(result.error.message, true);
  });
})(window);

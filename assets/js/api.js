/* Central API URL and transport helpers. runtime-config.js is generated for production. */
(function (global) {
  'use strict';
  const configured = (global.AERO3D_CONFIG && global.AERO3D_CONFIG.apiBaseUrl) || '';
  const localHost = ['local', 'host'].join('');
  const base = (configured || `http://${localHost}:8000`).replace(/\/+$/, '');

  const noProjectPaths = ['/api/health', '/api/ready', '/api/projects', '/api/process-video', '/api/video/upload'];
  function url(path) {
    if (path instanceof URL) return path.href;
    const value = String(path || '');
    if (/^(?:https?:)?\/\//i.test(value) || value.startsWith('data:') || value.startsWith('blob:')) return value;
    if (!value.startsWith('/api/')) return value;
    const result = new URL(base + value);
    const activeId = localStorage.getItem('aero3d.activeProjectId');
    const activeSlug = localStorage.getItem('aero3d.activeProjectSlug');
    if (activeId && !noProjectPaths.some((p) => value === p || value.startsWith(p + '?')) && !value.startsWith('/api/jobs/')) {
      if (!result.searchParams.has('project_id')) result.searchParams.set('project_id', activeId);
      if (activeSlug && !result.searchParams.has('project')) result.searchParams.set('project', activeSlug);
    }
    return result.href;
  }

  async function request(path, options) {
    if (global.AeroAuth) await global.AeroAuth.ready;
    const headers = new Headers(options && options.headers || {});
    const token = global.AeroAuth && global.AeroAuth.session && global.AeroAuth.session.access_token;
    if (token) headers.set('Authorization', `Bearer ${token}`);
    return fetch(url(path), {...(options || {}), headers}).then(async (response) => {
      if (!response.ok) {
        let message = `Request failed (${response.status})`;
        try {
          const body = await response.clone().json();
          message = body.detail || body.error || message;
        } catch (_) { /* retain the HTTP status */ }
        const error = new Error(message);
        error.status = response.status;
        throw error;
      }
      return response;
    });
  }

  async function upload(path, body, onProgress) {
    if (global.AeroAuth) await global.AeroAuth.ready;
    return new Promise((resolve, reject) => {
      const xhr = new XMLHttpRequest();
      xhr.open('POST', url(path), true);
      const token = global.AeroAuth && global.AeroAuth.session && global.AeroAuth.session.access_token;
      if (token) xhr.setRequestHeader('Authorization', `Bearer ${token}`);
      xhr.upload.onprogress = (event) => { if (event.lengthComputable && onProgress) onProgress(event.loaded, event.total); };
      xhr.onerror = () => reject(new Error('Upload connection failed.'));
      xhr.onload = () => resolve({
        ok: xhr.status >= 200 && xhr.status < 300,
        status: xhr.status,
        json: async () => { try { return JSON.parse(xhr.responseText); } catch (_) { return {}; } }
      });
      xhr.send(body);
    });
  }

  async function openXhr(xhr, method, path, async) {
    if (global.AeroAuth) await global.AeroAuth.ready;
    xhr.open(method, url(path), async !== false);
    const token = global.AeroAuth && global.AeroAuth.session && global.AeroAuth.session.access_token;
    if (token) xhr.setRequestHeader('Authorization', `Bearer ${token}`);
    return xhr;
  }

  const mediaUrls = new WeakMap();
  async function setMedia(element, path) {
    if (!element) return;
    const response = await request(path);
    const objectUrl = URL.createObjectURL(await response.blob());
    const oldUrl = mediaUrls.get(element);
    if (oldUrl) URL.revokeObjectURL(oldUrl);
    mediaUrls.set(element, objectUrl);
    element.src = objectUrl;
    return objectUrl;
  }

  async function download(path, filename) {
    const response = await request(path);
    const objectUrl = URL.createObjectURL(await response.blob());
    const anchor = document.createElement('a');
    anchor.href = objectUrl;
    anchor.download = filename || '';
    document.body.appendChild(anchor);
    anchor.click();
    anchor.remove();
    setTimeout(() => URL.revokeObjectURL(objectUrl), 60_000);
  }

  async function open(path) {
    const response = await request(path);
    const objectUrl = URL.createObjectURL(await response.blob());
    global.open(objectUrl, '_blank', 'noopener');
    setTimeout(() => URL.revokeObjectURL(objectUrl), 60_000);
  }

  global.AeroAPI = Object.freeze({ baseUrl: base, url, fetch: request, upload, openXhr, setMedia, download, open });
})(window);

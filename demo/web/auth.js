(() => {
  window.addEventListener('pageshow', event => { if (event.persisted) location.reload(); });
  const nativeFetch = window.fetch.bind(window);
  window.digitalSession = nativeFetch('/api/auth/me').then(async response => {
    if (!response.ok) { location.replace('/login'); throw new Error('Требуется вход'); }
    const account = await response.json(); window.digitalCsrf = account.csrf;
    const badge = document.getElementById('account-label');
    if (badge) badge.textContent = account.role === 'admin' ? 'Администратор' : 'Пользователь';
    const logout = document.getElementById('logout-button');
    if (logout) logout.onclick = async () => { await window.fetch('/api/auth/logout', {method:'POST'}); localStorage.removeItem('trace-last-job'); location.replace('/login'); };
    return account;
  });
  window.fetch = async (url, options = {}) => {
    const account = await window.digitalSession, headers = new Headers(options.headers || {});
    if (!['GET','HEAD','OPTIONS'].includes((options.method || 'GET').toUpperCase())) headers.set('X-CSRF-Token', account.csrf);
    const response = await nativeFetch(url, {...options, headers});
    if (response.status === 401) location.replace('/login');
    return response;
  };
})();

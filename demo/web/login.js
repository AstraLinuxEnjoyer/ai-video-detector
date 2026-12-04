(() => {
  const login = document.getElementById('login-form');
  const setup = document.getElementById('setup-form');
  const title = document.getElementById('login-title');
  const description = document.getElementById('login-description');
  const status = document.getElementById('login-status');
  const retry = document.getElementById('login-retry');
  let setupToken = null;

  function showLogin(message = '') {
    setup.reset();
    setup.hidden = true;
    setupToken = null;
    login.hidden = false;
    title.textContent = 'Вход в систему';
    document.title = 'Вход — Цифровой след';
    description.textContent = 'Войдите в учётную запись. Доступные действия определяются вашей ролью.';
    status.textContent = message;
    status.hidden = !message;
    status.classList.toggle('success', Boolean(message));
    if (message) login.elements.login.value = 'admin';
    login.elements[message ? 'password' : 'login'].focus();
  }

  async function loadState() {
    retry.hidden = true;
    status.hidden = false;
    status.classList.remove('success');
    status.textContent = 'Проверяем настройки входа…';
    login.hidden = true;
    setup.hidden = true;
    try {
      const response = await fetch('/api/auth/setup', {cache: 'no-store'});
      if (!response.ok) throw new Error('Не удалось проверить настройки. Проверьте, что локальный сервер работает, и повторите попытку.');
      const data = await response.json();
      if (typeof data.required !== 'boolean') throw new Error('Сервер не поддерживает настройку входа. Перезапустите программу после обновления.');
      if (!data.required) { showLogin(); return; }
      if (typeof data.csrf !== 'string') throw new Error('Не удалось подготовить настройку. Повторите проверку.');
      setupToken = data.csrf;
      title.textContent = 'Задайте пароль администратора';
      document.title = 'Первый запуск — Цифровой след';
      description.textContent = 'На этом компьютере всё готово к настройке. Создайте пароль для admin. Других пользователей вы добавите из панели администратора.';
      status.hidden = true;
      setup.hidden = false;
      setup.elements.password.focus();
    } catch (failure) {
      status.textContent = failure.message;
      retry.hidden = false;
    }
  }

  function busy(form, active, text) {
    const button = form.querySelector('button[type="submit"]');
    button.disabled = active;
    button.textContent = text;
    form.setAttribute('aria-busy', String(active));
  }

  document.getElementById('show-setup-password').onchange = event => {
    const type = event.target.checked ? 'text' : 'password';
    setup.elements.password.type = type;
    setup.elements.confirmation.type = type;
  };

  setup.onsubmit = async event => {
    event.preventDefault();
    const error = document.getElementById('setup-error');
    error.hidden = true;
    setup.elements.confirmation.removeAttribute('aria-invalid');
    if (setup.elements.password.value !== setup.elements.confirmation.value) {
      error.textContent = 'Пароли не совпадают. Повторите пароль.';
      error.hidden = false;
      setup.elements.confirmation.setAttribute('aria-invalid', 'true');
      setup.elements.confirmation.focus();
      return;
    }
    busy(setup, true, 'Сохраняем…');
    try {
      const response = await fetch('/api/auth/setup', {
        method: 'POST', headers: {'Content-Type': 'application/json', 'X-Setup-Token': setupToken},
        body: JSON.stringify({password: setup.elements.password.value, confirmation: setup.elements.confirmation.value})
      });
      const data = await response.json();
      if (response.status === 409) {
        showLogin('Пароль администратора уже установлен. Войдите в систему.');
        return;
      }
      if (!response.ok) throw new Error(typeof data.detail === 'string' ? data.detail : 'Не удалось сохранить пароль. Повторите попытку.');
      showLogin('Пароль установлен. Войдите под логином admin.');
    } catch (failure) {
      error.textContent = failure.message;
      error.hidden = false;
      try {
        const state = await fetch('/api/auth/setup', {cache: 'no-store'});
        if (state.ok) {
          const data = await state.json();
          if (data.required === false) { showLogin('Пароль администратора уже установлен. Войдите в систему.'); return; }
          setupToken = data.csrf || null;
        }
      } catch (_) { }
    } finally { busy(setup, false, 'Установить пароль'); }
  };

  login.onsubmit = async event => {
    event.preventDefault();
    const error = document.getElementById('login-error');
    error.hidden = true;
    busy(login, true, 'Входим…');
    try {
      const response = await fetch('/api/auth/login', {
        method: 'POST', headers: {'Content-Type': 'application/json'},
        body: JSON.stringify(Object.fromEntries(new FormData(login)))
      });
      const data = await response.json();
      if (!response.ok) throw new Error(typeof data.detail === 'string' ? data.detail : 'Проверьте логин и пароль');
      login.reset();
      localStorage.removeItem('trace-last-job');
      location.replace(data.role === 'admin' ? '/admin' : '/');
    } catch (failure) {
      error.textContent = failure.message;
      error.hidden = false;
    } finally { busy(login, false, 'Войти'); }
  };
  retry.onclick = loadState;
  window.addEventListener('pageshow', event => { if (event.persisted) location.reload(); });
  loadState();
})();

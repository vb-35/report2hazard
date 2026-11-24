(() => {
  // Show only the settings that apply to the chosen API.
  const form = document.querySelector('.provider-form');
  const api = document.querySelector('#provider-api');
  const sync = () => form.querySelectorAll('[data-for]').forEach(el => {
    el.hidden = !el.dataset.for.split(' ').includes(api.value);
  });
  if (form && api) { api.addEventListener('change', sync); sync(); }
  document.querySelectorAll('form[data-confirm]').forEach(f => f.addEventListener('submit', event => {
    if (!window.confirm(f.dataset.confirm)) event.preventDefault();
  }));
  document.querySelectorAll('form[data-busy]').forEach(f => f.addEventListener('submit', () => {
    const button = f.querySelector('button');
    button.textContent = f.dataset.busy; button.dataset.working = 'true';
    window.setTimeout(() => { button.disabled = true; });
  }));
})();

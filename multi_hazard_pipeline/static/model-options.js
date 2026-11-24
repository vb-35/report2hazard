// Show the selected provider's default model, model suggestions and set-up state.
document.querySelectorAll('.model-options').forEach(group => {
  const models = JSON.parse(group.dataset.models || '{}');
  const select = group.querySelector('.provider-select');
  const input = group.querySelector('.model-input');
  if (!select || !input) return;
  const update = () => {
    input.placeholder = models[select.value] || '';
    input.setAttribute('list', `model-suggestions-${select.value}`);
    group.querySelectorAll('.provider-key').forEach(note => { note.hidden = note.dataset.provider !== select.value; });
  };
  select.addEventListener('change', update);
  update();
});

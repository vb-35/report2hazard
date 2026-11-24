const form = document.querySelector('#upload-form');
const fileInput = form.elements.files;
const selection = document.querySelector('#selected-files');
const runner = form.elements.agent_runner;
const updateMethod = () => {
  const agent = document.querySelector('#segment-agent-options');
  const pipeline = document.querySelector('#pipeline-model-options');
  agent.hidden = agent.disabled = !runner.value;
  pipeline.hidden = pipeline.disabled = Boolean(runner.value);
  fileInput.accept = runner.value ? '.pdf' : '.docx,.pdf,.txt';
  const effort = form.elements.agent_effort;
  const current = effort.value;
  const levels = JSON.parse(runner.selectedOptions[0].dataset.efforts || '[]');
  effort.replaceChildren(new Option('Pipeline default', ''),
    ...levels.map(level => new Option(level, level, false, level === current)));
};
runner.addEventListener('change', updateMethod);
updateMethod();
fileInput.addEventListener('change', () => {
  const files = [...fileInput.files];
  selection.textContent = files.length
    ? files.length === 1 ? files[0].name : `${files.length} files selected`
    : 'No files selected';
});
form.addEventListener('submit', event => {
  const files = [...form.elements.files.files];
  const folder = form.elements.input_dir.value.trim();
  const mode = form.elements.report_mode.value;
  const message = document.querySelector('#upload-message');
  message.classList.remove('error');
  if (!mode) {
    event.preventDefault();
    message.classList.add('error');
    message.textContent = 'Choose whether this is a single report or a multi-report collection.';
    return;
  }
  if (Boolean(files.length) === Boolean(folder)) {
    event.preventDefault();
    message.classList.add('error');
    message.textContent = 'Choose report files or enter a folder, using just one of these options.';
    return;
  }
  if (runner.value && (mode !== 'single' || files.some(file => !file.name.toLowerCase().endsWith('.pdf')))) {
    event.preventDefault();
    message.classList.add('error');
    message.textContent = 'Agent segmentation takes a single report supplied as one or more companion PDFs.';
    return;
  }
  if (mode === 'multi' && files.length === 1 && !files[0].name.toLowerCase().endsWith('.pdf')) {
    event.preventDefault();
    message.classList.add('error');
    message.textContent = 'Choose exactly one PDF to split, or select multiple individual report files.';
    return;
  }
  if (files.reduce((total, file) => total + file.size, 0) >= 100 * 1024 * 1024) {
    event.preventDefault();
    message.classList.add('error');
    message.textContent = 'Please choose files totaling less than 100 MB.';
    return;
  }
  const submit = form.querySelector('button[type="submit"]');
  submit.disabled = true;
  submit.dataset.working = 'true';
  submit.textContent = 'Starting extraction…';
  message.textContent = 'Uploading your report… You will be taken to its progress page.';
});

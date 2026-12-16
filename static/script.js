const COLORS = {
  sadness: '#5b8def', joy: '#f2b134', love: '#e8618c',
  anger: '#e5533d', fear: '#8b6fd6', surprise: '#22b8a6'
};
const $ = (id) => document.getElementById(id);
const root = document.documentElement;
const input = $('text'), button = $('analyze'), errorBox = $('error');
let busy = false;

// Storage can be blocked (private mode), so every access is guarded
const store = {
  get(key, fallback) {
    try { return JSON.parse(localStorage.getItem(key)) ?? fallback; } catch { return fallback; }
  },
  set(key, value) {
    try { localStorage.setItem(key, JSON.stringify(value)); } catch {}
  }
};

// Theme: saved choice, otherwise the device setting
root.dataset.theme = store.get('theme', matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light');
$('theme').onclick = () => {
  root.dataset.theme = root.dataset.theme === 'dark' ? 'light' : 'dark';
  store.set('theme', root.dataset.theme);
};

// One bar per emotion
const rows = {};
for (const [name, color] of Object.entries(COLORS)) {
  const li = document.createElement('li');
  li.style.setProperty('--c', color);
  li.innerHTML = `<span>${name}</span><span class="track"><span class="fill"></span></span><span class="pct">0%</span>`;
  $('bars').append(li);
  rows[name] = li;
}

function update() {
  $('count').textContent = `${input.value.length} / 2000`;
  button.disabled = busy || !input.value.trim();
}

function show(data) {
  const name = data.predicted_emotion;
  root.style.setProperty('--accent', COLORS[name]);
  $('emotion').textContent = name;
  $('confidence').textContent = `${(data.confidence * 100).toFixed(1)}% confidence`;
  for (const [label, li] of Object.entries(rows)) {
    const pct = (data.all_probabilities[label] ?? 0) * 100;
    li.querySelector('.fill').style.width = `${pct}%`;
    li.querySelector('.pct').textContent = `${pct.toFixed(1)}%`;
  }
}

function renderHistory() {
  const items = store.get('history', []);
  $('history-wrap').hidden = !items.length;
  $('history').replaceChildren(...items.map((item) => {
    const li = document.createElement('li');
    const btn = document.createElement('button');
    const text = document.createElement('span');
    const meta = document.createElement('small');
    btn.type = 'button';
    btn.style.setProperty('--c', COLORS[item.predicted_emotion]);
    text.textContent = item.text; // textContent keeps user input from running as HTML
    meta.textContent = `${item.predicted_emotion}, ${(item.confidence * 100).toFixed(0)}%`;
    btn.append(text, meta);
    btn.onclick = () => { input.value = item.text; update(); show(item); };
    li.append(btn);
    return li;
  }));
}

async function analyze() {
  const text = input.value.trim();
  if (!text || busy) return;
  busy = true;
  update();
  errorBox.textContent = '';
  button.textContent = 'Analyzing';
  $('orb').classList.add('busy');

  try {
    const res = await fetch('/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      // The backend strips only straight apostrophes, so normalize curly ones
      body: JSON.stringify({ text: text.replace(/[‘’]/g, "'") })
    });
    if (!res.ok) {
      throw new Error(res.status === 503
        ? 'The model is still loading. Try again in a few seconds.'
        : `The server returned error ${res.status}. Try again.`);
    }
    const data = await res.json();
    show(data);
    store.set('history', [data, ...store.get('history', []).filter((i) => i.text !== data.text)].slice(0, 6));
    renderHistory();
    if (innerWidth <= 820) document.querySelector('.result').scrollIntoView({ behavior: 'smooth' });
  } catch (err) {
    errorBox.textContent = err instanceof TypeError ? 'Can’t reach the server. Check your connection and try again.' : err.message;
  } finally {
    busy = false;
    button.textContent = 'Analyze';
    $('orb').classList.remove('busy');
    update();
  }
}

async function checkHealth() {
  const status = $('status');
  try {
    const data = await (await fetch('/health')).json();
    if (!data.model_loaded) throw new Error();
    status.textContent = 'Model ready';
    status.className = 'status ok';
    setTimeout(checkHealth, 60000);
  } catch {
    status.textContent = 'Model unavailable';
    status.className = 'status down';
    setTimeout(checkHealth, 5000);
  }
}

input.addEventListener('input', update);
input.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) analyze();
});
button.onclick = analyze;
$('examples').onclick = (e) => {
  if (e.target.tagName !== 'BUTTON' || busy) return;
  input.value = e.target.textContent;
  update();
  analyze();
};
$('clear').onclick = () => { store.set('history', []); renderHistory(); };

update();
renderHistory();
checkHealth();

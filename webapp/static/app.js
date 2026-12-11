const $ = (id) => document.getElementById(id);
const drop = $('drop'), fileInput = $('file'), photo = $('photo'), overlay = $('overlay'), stage = $('stage');
let model = 'PP-OCRv5', lastFile = null, lastResult = null;

// ---------- server status
fetch('/api/health').then(r => r.json()).then(h => {
  $('status').classList.add('ok');
  $('statusText').textContent = `Ready · ${h.device}`;
  document.querySelectorAll('.seg-btn').forEach(b => { if (!h.models.includes(b.dataset.model)) b.disabled = true; });
}).catch(() => { $('status').classList.add('err'); $('statusText').textContent = 'Server not reachable'; });

// ---------- input: click, drag & drop, paste
drop.addEventListener('click', (e) => { if (!drop.classList.contains('has-image')) fileInput.click(); else e.preventDefault(); });
drop.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); fileInput.click(); } });
fileInput.addEventListener('change', () => fileInput.files[0] && handle(fileInput.files[0]));
['dragenter', 'dragover'].forEach(ev => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add('over'); }));
['dragleave', 'drop'].forEach(ev => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove('over'); }));
drop.addEventListener('drop', (e) => { const f = e.dataTransfer.files[0]; if (f) handle(f); });
window.addEventListener('paste', (e) => {
  const item = [...e.clipboardData.items].find(i => i.type.startsWith('image/'));
  if (item) handle(item.getAsFile());
});
$('newBtn').addEventListener('click', () => { fileInput.value = ''; fileInput.click(); });
$('showAll').addEventListener('change', () => lastResult && drawOverlay(lastResult));
window.addEventListener('resize', () => lastResult && drawOverlay(lastResult));
document.querySelectorAll('.seg-btn').forEach(btn => btn.addEventListener('click', () => {
  if (btn.disabled) return;
  document.querySelectorAll('.seg-btn').forEach(b => { b.classList.toggle('active', b === btn); b.setAttribute('aria-checked', b === btn); });
  model = btn.dataset.model;
  if (lastFile) send(lastFile);
}));
$('copyBtn').addEventListener('click', async () => {
  if (!lastResult?.plate) return;
  await navigator.clipboard.writeText(lastResult.plate);
  $('copyBtn').textContent = 'Copied ✓'; setTimeout(() => $('copyBtn').textContent = 'Copy number', 1200);
});

function handle(file) {
  if (!file.type.startsWith('image/')) { setHint('Please choose an image file.', true); return; }
  lastFile = file;
  photo.src = URL.createObjectURL(file);
  $('dropInner').hidden = true; stage.hidden = false; drop.classList.add('has-image'); $('newBtn').hidden = false;
  overlay.innerHTML = '';
  photo.onload = () => send(file);
}

async function send(file) {
  $('busy').hidden = false; setHint('Reading the plate…');
  const fd = new FormData(); fd.append('image', file); fd.append('model', model);
  try {
    const t0 = performance.now();
    const r = await fetch('/api/read', { method: 'POST', body: fd });
    const data = await r.json();
    if (!r.ok) throw new Error(data.detail || 'Request failed');
    data.roundtrip = Math.round(performance.now() - t0);
    lastResult = data; show(data);
  } catch (err) { setHint(err.message, true); }
  finally { $('busy').hidden = true; }
}

function show(d) {
  const plate = $('plate');
  plate.classList.toggle('empty', !d.plate);
  $('plateText').textContent = d.plate ? formatPlate(d.plate) : 'No plate found';
  $('meta').hidden = !d.plate;
  if (d.plate) {
    const pct = Math.round(d.confidence * 100);
    $('confVal').textContent = pct + '%';
    $('confBar').style.width = pct + '%';
    $('confBar').style.background = pct >= 90 ? 'var(--ok)' : pct >= 70 ? 'var(--warn)' : 'var(--bad)';
    const fc = $('formatChip');
    fc.textContent = d.valid_format ? '✓ valid Indian format' : '⚠ unusual format';
    fc.className = 'chip ' + (d.valid_format ? 'ok' : 'warn');
    $('timeChip').textContent = `${Math.round(d.timings_ms.total)} ms on ${d.device}`;
    $('modelChip').textContent = d.model;
    drawCrop(d);
    setHint(d.confidence < 0.8 ? 'Low confidence: double-check the number.' : '');
    addHistory(d);
  } else {
    setHint(`No plate-like text found (${d.texts.length} text regions checked). Try a closer or sharper photo.`, true);
  }
  drawOverlay(d);
}

// e.g. MH20EE7601 -> "MH 20 EE 7601"
function formatPlate(p) {
  const m = p.match(/^([A-Z]{2})(\d{1,2})([A-Z]{0,3})(\d{1,4})$/);
  if (m) return [m[1], m[2], m[3], m[4]].filter(Boolean).join(' ');
  const bh = p.match(/^(\d{2})(BH)(\d{4})([A-Z]{1,2})$/);
  return bh ? bh.slice(1).join(' ') : p;
}

function drawOverlay(d) {
  const [W, H] = d.image_size;
  const r = photo.getBoundingClientRect(), s = stage.getBoundingClientRect();
  overlay.setAttribute('viewBox', `0 0 ${W} ${H}`);
  Object.assign(overlay.style, { left: (r.left - s.left) + 'px', top: (r.top - s.top) + 'px', width: r.width + 'px', height: r.height + 'px' });
  const sw = Math.max(2, W / r.width * 2);
  let html = '';
  if ($('showAll').checked) for (const t of d.texts) html += `<polygon class="box" style="stroke-width:${sw}" points="${t.quad.map(p => p.join(',')).join(' ')}"><title>${t.text} (${t.score})</title></polygon>`;
  if (d.box) { const [x1, y1, x2, y2] = d.box; html += `<rect class="plate-box ${d.valid_format ? '' : 'bad'}" style="stroke-width:${sw * 1.5}" x="${x1}" y="${y1}" width="${x2 - x1}" height="${y2 - y1}" rx="${sw * 2}"/>`; }
  overlay.innerHTML = html;
}

function drawCrop(d) {
  const [x1, y1, x2, y2] = d.box, pad = 0.15 * (y2 - y1);
  const sx = Math.max(0, x1 - pad), sy = Math.max(0, y1 - pad), sw = Math.min(photo.naturalWidth - sx, x2 - x1 + 2 * pad), sh = Math.min(photo.naturalHeight - sy, y2 - y1 + 2 * pad);
  const c = $('crop'), scale = Math.min(4, 360 / sw);
  c.width = sw * scale; c.height = sh * scale;
  const ctx = c.getContext('2d'); ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(photo, sx, sy, sw, sh, 0, 0, c.width, c.height);
}

function addHistory(d) {
  const ul = $('history');
  if (ul.querySelector('.muted')) ul.innerHTML = '';
  const li = document.createElement('li');
  li.innerHTML = `<img src="${photo.src}" alt=""><span class="num">${formatPlate(d.plate)}</span><span class="muted">${Math.round(d.confidence * 100)}%</span><span class="t">${new Date().toLocaleTimeString()}</span>`;
  ul.prepend(li);
  while (ul.children.length > 12) ul.lastChild.remove();
}

function setHint(text, isErr = false) { const h = $('hint'); h.textContent = text; h.classList.toggle('err', isErr); h.hidden = !text; }

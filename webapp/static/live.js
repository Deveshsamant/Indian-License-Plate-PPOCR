const $ = (id) => document.getElementById(id);
const video = $('video'), ov = $('ov'), octx = ov.getContext('2d'), stage = $('vstage');
const cap = document.createElement('canvas'), cctx = cap.getContext('2d');
const MAX_W = 1280, STEP = 0.1;                         // frame width sent to the server; analysis step (s)

const state = {
  ws: null, source: null, mode: 'live', running: false, awaiting: false,
  result: null, prev: {}, vel: {}, rows: new Map(),
  calib: JSON.parse(localStorage.getItem('lpr_calib') || 'null'),   // {points:[[nx,ny]...] normalised, width_m, length_m}
  calibrating: false, calibPts: [], frameSize: [0, 0], analysisT: 0, startedAt: 0,
};

// ------------------------------------------------------------------ websocket
function connect() {
  const ws = new WebSocket(`${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}/ws/traffic`);
  ws.binaryType = 'arraybuffer';
  ws.onopen = () => { setStatus('ok', 'Connected'); sendConfig(); };
  ws.onclose = () => { setStatus('err', 'Disconnected – retrying…'); state.awaiting = false; setTimeout(connect, 1500); };
  ws.onmessage = (e) => onMessage(JSON.parse(e.data));
  state.ws = ws;
}
fetch('/api/health').then(r => r.json()).then(h => {
  setStatus('ok', `Ready · ${h.device}`);
  if (!h.traffic) setStatus('err', 'Vehicle model missing');
  [...$('model').options].forEach(o => { o.disabled = !h.models.includes(o.value); });
}).catch(() => setStatus('err', 'Server not reachable'));
connect();

function sendConfig(extra = {}) {
  if (state.ws?.readyState !== 1) return;
  const cfg = { speed_limit: +$('limit').value || null, mode: state.mode, model: $('model').value, ...extra };
  if (state.calib && state.frameSize[0]) {
    cfg.calibration = { points: state.calib.points.map(([x, y]) => [x * state.frameSize[0], y * state.frameSize[1]]),
                        width_m: state.calib.width_m, length_m: state.calib.length_m };
  } else cfg.calibration = null;
  state.ws.send(JSON.stringify(cfg));
}

function onMessage(m) {
  if (m.type === 'error') { setStatus('err', m.message); return; }
  if (m.type === 'config') { $('calState').textContent = m.calibrated ? '✓ calibrated' : '≈ uncalibrated';
                             $('calState').className = 'chip ' + (m.calibrated ? 'ok' : 'warn'); return; }
  if (m.type !== 'result') return;
  state.awaiting = false;
  for (const tr of m.tracks) {                          // per-track velocity for smooth extrapolation
    const p = state.prev[tr.id];
    if (p && m.t > p.t) state.vel[tr.id] = tr.box.map((v, i) => (v - p.box[i]) / (m.t - p.t));
    state.prev[tr.id] = { box: tr.box, t: m.t };
  }
  state.result = m;
  try {
    for (const ev of m.events) ev.kind === 'merge' ? mergeRow(ev) : upsertRow(ev);
    for (const tr of m.tracks) liveRow(tr);
    updateStats(m);
  } finally {                                           // always request the next frame, even if a UI update failed;
    if (state.running) {                                // a timer (not requestAnimationFrame) keeps going in background tabs
      if (state.mode === 'analysis') nextAnalysisStep(); else setTimeout(pumpLive, 0);
    }
  }
}

// ------------------------------------------------------------------ sources
$('openBtn').onclick = () => $('videoFile').click();
$('videoFile').onchange = () => {
  const f = $('videoFile').files[0]; if (!f) return;
  stopRun(); stopCamera();
  video.srcObject = null; video.src = URL.createObjectURL(f); video.loop = false;
  state.source = 'file'; resetSession();
  $('videoFile').value = '';                                // so picking the same file again still loads it
  video.onloadedmetadata = () => { setFrameSize(); video.currentTime = 0; $('runBtn').disabled = false;
                                   $('placeholder').hidden = true; $('runBtn').textContent = '▶ Start analysis'; draw(); };
};
$('camBtn').onclick = async () => {
  if (state.source === 'webcam') { stopRun(); stopCamera(); return; }
  try {
    const s = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 1280 }, height: { ideal: 720 } }, audio: false });
    stopRun(); video.src = ''; video.srcObject = s; await video.play();
    state.source = 'webcam'; resetSession(); setFrameSize();
    $('placeholder').hidden = true; $('camBtn').textContent = 'Stop webcam'; $('runBtn').disabled = false;
    setMode('live'); startRun();
  } catch (e) { alert('Could not open the webcam: ' + e.message); }
};
function stopCamera() {
  if (video.srcObject) video.srcObject.getTracks().forEach(t => t.stop());
  video.srcObject = null; $('camBtn').textContent = 'Use webcam';
  if (state.source === 'webcam') { state.source = null; $('runBtn').disabled = true; $('placeholder').hidden = false; }
}
function setFrameSize() {
  const s = Math.min(1, MAX_W / video.videoWidth);
  state.frameSize = [Math.round(video.videoWidth * s), Math.round(video.videoHeight * s)];
  cap.width = state.frameSize[0]; cap.height = state.frameSize[1];
  sendConfig();
}

// ------------------------------------------------------------------ run control
$('runBtn').onclick = () => state.running ? stopRun() : startRun();
document.querySelectorAll('.seg-btn').forEach(b => b.onclick = () => { const was = state.running; stopRun(); setMode(b.dataset.mode); if (was) startRun(); });
function setMode(mode) {
  state.mode = mode;
  document.querySelectorAll('.seg-btn').forEach(b => { b.classList.toggle('active', b.dataset.mode === mode); b.setAttribute('aria-checked', b.dataset.mode === mode); });
  if (state.source === 'webcam' && mode === 'analysis') setMode('live');   // a live camera cannot be stepped through
  sendConfig();
}
function startRun() {
  if (!state.source || state.calibrating) return;
  state.running = true; state.startedAt = performance.now();
  $('runBtn').textContent = '⏸ Pause';
  if (state.source === 'file') {
    if (video.ended || video.currentTime >= video.duration - 0.05) { video.currentTime = 0; resetSession(); }   // run again = fresh count
    if (state.mode === 'live') { video.play(); pumpLive(); }
    else { video.pause(); state.analysisT = video.currentTime; $('progress').hidden = false; nextAnalysisStep(true); }
  } else pumpLive();
}
function stopRun() {
  state.running = false;
  if (state.source === 'file') video.pause();
  $('runBtn').textContent = state.source === 'file' && video.currentTime > 0 ? '▶ Resume' : '▶ Start analysis';
}
video.addEventListener('ended', () => { if (state.mode === 'live') finish(); });
function finish() {
  stopRun(); $('runBtn').textContent = '↻ Run again';
  setTimeout(() => sendFrameFlush(), 300);
}

async function pumpLive() {
  if (!state.running || state.awaiting || state.mode !== 'live') return;
  if (state.source === 'file' && video.ended) return finish();
  await sendFrame(state.source === 'file' ? video.currentTime : performance.now() / 1000);
}
async function nextAnalysisStep(first = false) {
  if (!state.running) return;
  if (!first) state.analysisT += STEP;
  if (state.analysisT >= video.duration - 0.01) { $('progressBar').style.width = '100%'; return finish(); }
  video.currentTime = state.analysisT;
  await new Promise(r => video.addEventListener('seeked', r, { once: true }));
  $('progressBar').style.width = (100 * state.analysisT / video.duration).toFixed(1) + '%';
  await sendFrame(state.analysisT);
}
async function sendFrame(t) {
  if (state.ws?.readyState !== 1 || !video.videoWidth) return;
  state.awaiting = true;
  cctx.drawImage(video, 0, 0, cap.width, cap.height);
  const blob = await new Promise(r => cap.toBlob(r, 'image/jpeg', 0.85));
  const jpg = new Uint8Array(await blob.arrayBuffer());
  const msg = new Uint8Array(8 + jpg.length);
  new DataView(msg.buffer).setFloat64(0, t, true); msg.set(jpg, 8);
  state.ws.send(msg);
}
async function sendFrameFlush() {                           // tell the tracker time has moved on so vehicles are closed
  if (state.ws?.readyState !== 1 || !cap.width) return;
  cctx.fillStyle = '#000'; cctx.fillRect(0, 0, cap.width, cap.height);
  const blob = await new Promise(r => cap.toBlob(r, 'image/jpeg', 0.5));
  const jpg = new Uint8Array(await blob.arrayBuffer());
  const msg = new Uint8Array(8 + jpg.length);
  new DataView(msg.buffer).setFloat64(0, (state.result?.t || 0) + 5, true); msg.set(jpg, 8);
  state.ws.send(msg);
}
function resetSession() {
  state.rows.clear(); state.prev = {}; state.vel = {}; state.result = null; renderLog(); updateStats(null);
  sendConfig({ reset: true }); $('progress').hidden = true; $('progressBar').style.width = '0';
}
$('resetBtn').onclick = () => { stopRun(); if (state.source === 'file') video.currentTime = 0; resetSession(); };
$('limit').onchange = () => { sendConfig(); renderLog(); };
$('model').onchange = () => sendConfig();
$('onlyViol').onchange = () => renderLog();

// ------------------------------------------------------------------ calibration
$('calBtn').onclick = () => {
  if (!state.source) { alert('Open a video or start the webcam first.'); return; }
  stopRun(); state.calibrating = true; state.calibPts = [];
  $('calibHint').hidden = false; $('calibForm').hidden = false; $('calSave').disabled = true;
  if (state.calib) { $('calW').value = state.calib.width_m; $('calL').value = state.calib.length_m; }
};
ov.addEventListener('click', (e) => {
  if (!state.calibrating || state.calibPts.length >= 4) return;
  const r = ov.getBoundingClientRect(), v = videoRect();
  const nx = (e.clientX - r.left - v.x) / v.w, ny = (e.clientY - r.top - v.y) / v.h;
  if (nx < 0 || ny < 0 || nx > 1 || ny > 1) return;
  state.calibPts.push([nx, ny]);
  $('calSave').disabled = state.calibPts.length < 4;
});
$('calibForm').onsubmit = (e) => {
  e.preventDefault();
  state.calib = { points: state.calibPts, width_m: +$('calW').value, length_m: +$('calL').value };
  localStorage.setItem('lpr_calib', JSON.stringify(state.calib));
  endCalib(); sendConfig();
};
$('calCancel').onclick = () => endCalib();
$('calClear').onclick = () => { state.calib = null; localStorage.removeItem('lpr_calib'); endCalib(); sendConfig(); };
function endCalib() { state.calibrating = false; state.calibPts = []; $('calibHint').hidden = true; $('calibForm').hidden = true; }

// ------------------------------------------------------------------ drawing
function videoRect() {                                     // where the video picture sits inside the stage (object-fit: contain)
  const W = ov.width / devicePixelRatio, H = ov.height / devicePixelRatio;
  const vw = video.videoWidth || 16, vh = video.videoHeight || 9, s = Math.min(W / vw, H / vh);
  return { x: (W - vw * s) / 2, y: (H - vh * s) / 2, w: vw * s, h: vh * s };
}
function draw() {
  const dpr = devicePixelRatio || 1, W = stage.clientWidth, H = stage.clientHeight;
  if (ov.width !== Math.round(W * dpr) || ov.height !== Math.round(H * dpr)) { ov.width = Math.round(W * dpr); ov.height = Math.round(H * dpr); }
  octx.setTransform(dpr, 0, 0, dpr, 0, 0); octx.clearRect(0, 0, W, H);
  const v = videoRect();
  const pts = state.calibrating ? state.calibPts : state.calib?.points;
  if (pts?.length) {                                        // calibration rectangle
    octx.save(); octx.strokeStyle = '#38bdf8'; octx.fillStyle = 'rgba(56,189,248,.12)'; octx.lineWidth = 2; octx.setLineDash([6, 4]);
    octx.beginPath(); pts.forEach(([x, y], i) => { const X = v.x + x * v.w, Y = v.y + y * v.h; i ? octx.lineTo(X, Y) : octx.moveTo(X, Y); });
    if (pts.length === 4) octx.closePath(); octx.stroke(); if (pts.length === 4) octx.fill();
    octx.setLineDash([]); pts.forEach(([x, y], i) => { octx.fillStyle = '#38bdf8'; octx.beginPath(); octx.arc(v.x + x * v.w, v.y + y * v.h, 5, 0, 7); octx.fill();
      octx.fillStyle = '#fff'; octx.font = '600 11px system-ui'; octx.fillText(i + 1, v.x + x * v.w + 7, v.y + y * v.h - 7); });
    octx.restore();
  }
  const m = state.result;
  if (m && state.source && !state.calibrating) {
    const s = v.w / m.size[0];
    const now = state.source === 'file' ? video.currentTime : performance.now() / 1000;
    const dt = state.mode === 'live' ? Math.max(0, Math.min(0.6, now - m.t)) : 0;
    const limit = +$('limit').value;
    for (const tr of m.tracks) {
      const vel = state.vel[tr.id] || [0, 0, 0, 0];
      const b = tr.box.map((val, i) => val + vel[i] * dt);
      const x = v.x + b[0] * s, y = v.y + b[1] * s, w = (b[2] - b[0]) * s, h = (b[3] - b[1]) * s;
      const over = tr.speed != null && !tr.approx && limit && tr.speed > limit;
      const color = tr.violation || over ? '#ef4444' : tr.confirmed ? '#22c55e' : '#facc15';
      if ($('trails').checked && tr.trail.length > 1) {
        octx.strokeStyle = color + '99'; octx.lineWidth = 2; octx.beginPath();
        tr.trail.forEach(([tx, ty], i) => { const X = v.x + tx * s, Y = v.y + ty * s; i ? octx.lineTo(X, Y) : octx.moveTo(X, Y); }); octx.stroke();
      }
      octx.strokeStyle = color; octx.lineWidth = 2.5; octx.strokeRect(x, y, w, h);
      const parts = [tr.type ? `#${tr.id} ${tr.type}` : `#${tr.id}`];
      if (showPlate(tr)) parts.push(tr.confirmed ? tr.plate : tr.plate + '?');
      if (tr.speed != null) parts.push(`${tr.approx ? '≈' : ''}${Math.round(tr.speed)} km/h`);
      const label = parts.join('  ·  ');
      octx.font = '600 13px system-ui'; const tw = octx.measureText(label).width + 12;
      const ly = y > 24 ? y - 22 : y + h + 2;
      octx.fillStyle = color; roundRect(x, ly, tw, 20, 5); octx.fill();
      octx.fillStyle = color === '#facc15' ? '#111' : '#fff'; octx.fillText(label, x + 6, ly + 14);
    }
  }
  requestAnimationFrame(draw);
}
function roundRect(x, y, w, h, r) { octx.beginPath(); octx.moveTo(x + r, y); octx.arcTo(x + w, y, x + w, y + h, r); octx.arcTo(x + w, y + h, x, y + h, r); octx.arcTo(x, y + h, x, y, r); octx.arcTo(x, y, x + w, y, r); octx.closePath(); }
requestAnimationFrame(draw);

// ------------------------------------------------------------------ vehicle log
function liveRow(tr) {                                     // keep the log fresh while a vehicle is on screen
  const row = state.rows.get(tr.id);
  if (!row && (tr.hits < 4 || (!tr.confirmed && tr.speed == null))) return;   // only stable vehicles enter the log
  const r = row || { id: tr.id, t_first: state.result?.t };
  Object.assign(r, { type: tr.type ?? r.type, plate: tr.plate ?? r.plate, plate_conf: tr.plate_conf, confirmed: tr.confirmed, speed: tr.speed,
                     approx: tr.approx, violation: tr.violation || r.violation, t_last: state.result?.t,
                     median_speed: tr.median_speed ?? r.median_speed, max_speed: tr.max_speed ?? r.max_speed, live: true });
  state.rows.set(tr.id, r); scheduleRender();
}
function mergeRow(ev) {                                    // the same vehicle was seen again: one row, its old number
  const a = state.rows.get(ev.alias), r = state.rows.get(ev.id);
  if (a) state.rows.set(ev.id, { ...a, ...(r || {}), id: ev.id, t_first: Math.min(a.t_first ?? Infinity, r?.t_first ?? Infinity) });
  state.rows.delete(ev.alias); delete state.prev[ev.alias]; delete state.vel[ev.alias]; scheduleRender();
}
function upsertRow(ev) {
  const r = state.rows.get(ev.id) || {};
  const merged = { ...r, ...Object.fromEntries(Object.entries(ev).filter(([, v]) => v !== null && v !== undefined)) };
  if (ev.kind === 'exit') merged.live = false;
  state.rows.set(ev.id, merged); scheduleRender();
}
let renderPending = false;
function scheduleRender() { if (!renderPending) { renderPending = true; setTimeout(() => { renderPending = false; renderLog(); }, 250); } }
function fmtT(t) { if (t == null) return ''; if (state.source === 'webcam') return new Date().toLocaleTimeString(); const m = Math.floor(t / 60), s = (t % 60).toFixed(1); return `${m}:${s.padStart(4, '0')}`; }
function fmtPlate(p) {
  const m = p?.match(/^([A-Z]{2})(\d{1,2})([A-Z]{0,3})(\d{1,4})$/);
  return m ? [m[1], m[2], m[3], m[4]].filter(Boolean).join(' ') : (p || '');
}
function renderLog() {
  const ul = $('vlog'), limit = +$('limit').value;
  let rows = [...state.rows.values()].sort((a, b) => (b.t_first ?? 0) - (a.t_first ?? 0));
  rows.forEach(r => { r.over = !r.approx && (r.median_speed ?? 0) > limit; });   // limits need calibrated speeds
  if ($('onlyViol').checked) rows = rows.filter(r => r.violation || r.over);
  $('csvBtn').disabled = state.rows.size === 0;
  if (!rows.length) { ul.innerHTML = `<li class="muted">${state.rows.size ? 'No violations' : 'No vehicles yet'}</li>`; return; }
  ul.innerHTML = rows.slice(0, 200).map(r => `
    <li class="${r.violation || r.over ? 'viol' : ''}" data-t="${r.t_first ?? ''}">
      ${r.snapshot ? `<img src="${r.snapshot}" alt="">` : '<span class="noimg"></span>'}
      <div class="who">
        <span class="plate-mini ${r.confirmed ? '' : 'unconf'}">${showPlate(r) ? fmtPlate(r.plate) : (r.live ? 'reading…' : 'not read')}</span>
        ${r.plate_img && showPlate(r) ? `<img class="pimg" src="${r.plate_img}" alt="plate">` : ''}
        <span class="muted small">#${r.id}${r.type ? ' · ' + r.type : ''} · ${fmtT(r.t_first)}${r.live ? ' · on screen' : ''}</span>
      </div>
      <div class="spd">
        <b title="median speed while tracked">${r.median_speed ? (r.approx ? '≈' : '') + Math.round(r.median_speed) : '–'}</b><span class="muted small">km/h${r.max_speed ? ` · max ${Math.round(r.max_speed)}` : ''}</span>
        ${r.violation || r.over ? '<span class="badge">OVER LIMIT</span>' : ''}
      </div>
    </li>`).join('');
}
$('vlog').onclick = (e) => {
  const li = e.target.closest('li[data-t]'); if (!li || state.source !== 'file' || li.dataset.t === '') return;
  stopRun(); video.currentTime = +li.dataset.t;
};
// a plate guess that is not confirmed yet is shown only when it is plausible (length of an Indian plate, decent confidence)
function showPlate(t) { return !!t.plate && (t.confirmed || (t.plate_conf >= 0.5 && t.plate.length >= 6 && t.plate.length <= 11)); }
let slowFrames = 0;
function updateStats(m) {
  if (m && m.timings_ms) {                                  // tell the user when the GPU is being throttled
    slowFrames = m.timings_ms.detection > 600 ? slowFrames + 1 : 0;
    if (slowFrames === 5) setStatus('err', 'GPU running slowly – laptop power/heat limit? (see README)');
    if (slowFrames === 0 && $('statusText').textContent.startsWith('GPU running slowly')) setStatus('ok', 'Connected');
  }
  const rows = [...state.rows.values()], limit = +$('limit').value;
  $('sVehicles').textContent = m ? m.stats.vehicles : 0;
  $('sOnScreen').textContent = m ? m.stats.on_screen : 0;
  $('sPlates').textContent = rows.filter(r => r.confirmed).length;
  $('sViol').textContent = rows.filter(r => r.violation || (!r.approx && (r.median_speed ?? 0) > limit)).length;
  const sp = rows.map(r => r.median_speed).filter(Boolean);
  $('sAvg').textContent = sp.length ? Math.round(sp.reduce((a, b) => a + b, 0) / sp.length) + ' km/h' : '–';
  if (m) {
    let sub = state.mode === 'analysis' ? 'accurate mode' : 'real-time mode';
    if (state.mode === 'analysis' && state.source === 'file') {
      const el = (performance.now() - state.startedAt) / 1000;
      sub = `${(state.analysisT / Math.max(el, 0.01)).toFixed(2)}× real time`;
    }
    $('sFps').innerHTML = `${m.stats.fps} fps<span class="k sub2">${sub}</span>`;
  }
}
$('csvBtn').onclick = () => {
  const cols = ['id', 'plate', 'confirmed', 'plate_conf', 'median_speed_kmh', 'max_speed_kmh', 'speed_estimate', 'violation', 'violation_speed_kmh', 'first_seen_s', 'last_seen_s'];
  const limit = +$('limit').value;
  const lines = [cols.join(',')].concat([...state.rows.values()].sort((a, b) => a.id - b.id).map(r => [
    r.id, r.plate || '', !!r.confirmed, r.plate_conf ?? '', r.median_speed ?? '', r.max_speed ?? '', r.approx ? 'approximate' : 'calibrated',
    !!(r.violation || (!r.approx && (r.median_speed ?? 0) > limit)), r.violation_speed ?? '', r.t_first ?? '', r.t_last ?? ''].join(',')));
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([lines.join('\n')], { type: 'text/csv' }));
  a.download = `traffic_log_${new Date().toISOString().slice(0, 19).replace(/[:T]/g, '-')}.csv`; a.click();
};
function setStatus(kind, text) { $('status').className = 'status ' + kind; $('statusText').textContent = text; }

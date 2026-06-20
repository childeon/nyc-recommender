const API = window.location.origin;
const SESSION = 'web_' + crypto.randomUUID().slice(0, 10);

const PROFILES = [
  'quiet_literary', 'arts_museum', 'parks_waterfront',
  'performance_night', 'food_plus_culture', 'hidden_gems',
  'iconic_tourist', 'neighborhood_explorer',
];

const COMPARE_MODELS = ['popularity_v1', 'lightgbm_ranker_v1', 'ranker_reranker_v1'];

let state = { profile: 'quiet_literary', mode: '', seed: randomSeed() };
let toastTimer = null;


(function init() {
  buildChips('profile-row', PROFILES, p => p.replace(/_/g, ' '), p => selectProfile(p), state.profile, 'data-profile');
  loadMetadata();

  document.getElementById('query').addEventListener('keydown', e => { if (e.key === 'Enter') search(); });
  document.getElementById('search-btn').addEventListener('click', search);
  document.getElementById('compare-run').addEventListener('click', runCompare);
  document.getElementById('compare-query').addEventListener('keydown', e => { if (e.key === 'Enter') runCompare(); });

  document.getElementById('max-travel').addEventListener('input', function() {
    document.getElementById('travel-val').textContent = this.value + 'm';
  });
  document.getElementById('time-budget').addEventListener('input', function() {
    document.getElementById('budget-val').textContent = this.value + 'm';
  });
  document.getElementById('freshness').addEventListener('input', function() {
    document.getElementById('freshness-val').textContent = this.value + '%';
  });
  document.getElementById('refresh-results').addEventListener('click', function() {
    state.seed = randomSeed();
    search({ keepSeed: true });
  });

  document.getElementById('settings-toggle').addEventListener('click', toggleSettings);
  document.getElementById('locate-btn').addEventListener('click', detectLocation);

  document.querySelectorAll('.nav-btn').forEach(btn => {
    btn.addEventListener('click', () => navigate(btn.dataset.page, btn));
  });
})();


function navigate(page, btn) {
  document.querySelectorAll('.page').forEach(p => p.classList.remove('active'));
  document.getElementById('page-' + page).classList.add('active');
  document.querySelectorAll('.nav-btn').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  if (page === 'metrics') loadMetrics();
}


function buildChips(containerId, items, labelFn, onSelect, activeVal, dataAttr) {
  const row = document.getElementById(containerId);
  row.innerHTML = '';
  items.forEach(item => {
    const btn = document.createElement('button');
    btn.className = 'chip' + (item === activeVal ? ' active' : '');
    btn.textContent = labelFn(item);
    btn.setAttribute(dataAttr, item);
    btn.addEventListener('click', () => onSelect(item));
    row.appendChild(btn);
  });
}

function selectProfile(p) {
  state.profile = p;
  document.querySelectorAll('#profile-row .chip').forEach(c => {
    c.classList.toggle('active', c.dataset.profile === p);
  });
}

function selectMode(m) {
  state.mode = m;
  document.querySelectorAll('#mode-row .chip').forEach(c => {
    c.classList.toggle('active', c.dataset.mode === m);
  });
}


function detectLocation() {
  if (!navigator.geolocation) { toast('Geolocation not supported'); return; }
  const btn   = document.getElementById('locate-btn');
  const label = document.getElementById('locate-label');
  btn.classList.add('locating');
  label.textContent = 'locating...';
  navigator.geolocation.getCurrentPosition(
    pos => {
      document.getElementById('lat').value = pos.coords.latitude.toFixed(4);
      document.getElementById('lng').value = pos.coords.longitude.toFixed(4);
      btn.classList.remove('locating');
      label.textContent = 'detected';
      setTimeout(() => { label.textContent = 'detect'; }, 2500);
    },
    () => {
      btn.classList.remove('locating');
      label.textContent = 'detect';
      toast('Location access denied');
    },
    { timeout: 8000 }
  );
}


let settingsOpen = false;

function toggleSettings() {
  settingsOpen = !settingsOpen;
  document.getElementById('settings-panel').classList.toggle('open', settingsOpen);
  document.getElementById('settings-icon').classList.toggle('open', settingsOpen);
  document.getElementById('settings-label').textContent = settingsOpen ? 'hide' : 'settings';
}


async function loadMetadata() {
  try {
    const r = await fetch(API + '/metadata');
    if (!r.ok) return;
    const { modes } = await r.json();
    if (!modes?.length) return;
    const row = document.getElementById('mode-row');
    row.innerHTML = '';
    const anyBtn = document.createElement('button');
    anyBtn.className = 'chip active';
    anyBtn.textContent = 'any';
    anyBtn.dataset.mode = '';
    anyBtn.addEventListener('click', () => selectMode(''));
    row.appendChild(anyBtn);
    modes.forEach(m => {
      const btn = document.createElement('button');
      btn.className = 'chip';
      btn.textContent = m.replace(/_/g, ' ');
      btn.dataset.mode = m;
      btn.addEventListener('click', () => selectMode(m));
      row.appendChild(btn);
    });
  } catch {}
}


async function search(options = {}) {
  const query = document.getElementById('query').value.trim();
  if (!query) return;

  showLoading(true);
  const freshness = parseInt(document.getElementById('freshness').value) / 100;
  if (freshness > 0 && !options.keepSeed) state.seed = randomSeed();

  const body = {
    query,
    user_profile: state.profile,
    latitude:  parseFloat(document.getElementById('lat').value)  || 40.7549,
    longitude: parseFloat(document.getElementById('lng').value)  || -73.9840,
    max_travel_minutes:  parseInt(document.getElementById('max-travel').value),
    time_budget_minutes: parseInt(document.getElementById('time-budget').value),
    model_version: document.getElementById('model').value,
    top_k: 10,
    exploration_mode: state.mode || null,
    freshness,
    random_seed: state.seed,
  };

  try {
    const r = await fetch(API + '/rank', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    });
    if (!r.ok) throw new Error(`${r.status}`);
    const data = await r.json();
    showLoading(false);
    renderResults(data);
  } catch (err) {
    showLoading(false);
    document.getElementById('results-list').innerHTML =
      `<div class="empty">Couldn't reach the API.<br><br>Start the server with:<br><code style="font-size:11px;color:var(--text-muted)">uvicorn scripts.api:app --reload --port 8000</code></div>`;
  }
}

function showLoading(on) {
  document.getElementById('loading').classList.toggle('visible', on);
  document.getElementById('results-status').style.display = 'none';
  if (on) document.getElementById('results-list').innerHTML = '';
}

function renderResults(data) {
  const recs  = data.recommendations ?? [];
  const mode  = data.intent?.exploration_mode ?? 'general';
  const status = document.getElementById('results-status');

  status.style.display = 'block';
  status.innerHTML = `<span class="hl">${recs.length}</span> places &nbsp;·&nbsp; intent <span class="hl">${esc(mode)}</span>`;

  if (!recs.length) {
    document.getElementById('results-list').innerHTML = '<div class="empty">No results found for this query.</div>';
    return;
  }

  document.getElementById('results-list').innerHTML = recs.map(rec => `
    <div class="card">
      <div class="card-rank">${pad2(rec.rank)}</div>
      <div class="card-name">${esc(rec.name)}</div>
      <div class="card-meta">
        <span>${esc(rec.normalized_place_type)}</span>
        <span class="dot"></span>
        <span>${rec.travel_minutes} min</span>
        <span class="dot"></span>
        <span>${rec.distance_km} km</span>
      </div>
      <div class="card-body">${esc(rec.explanation)}</div>
      <div class="card-tags">${parseTags(rec.vibe_tags).map(t => `<span class="tag">${esc(t)}</span>`).join('')}</div>
      <div class="card-foot">
        <span class="card-score">${Number(rec.score).toFixed(4)}</span>
        <div class="card-actions">
          <button class="action-btn"
            data-place="${esc(rec.place_id)}"
            data-rank="${rec.rank}"
            data-model="${esc(rec.model_version)}"
            data-event="saved"
            onclick="feedback(this)">save</button>
          <button class="action-btn"
            data-place="${esc(rec.place_id)}"
            data-rank="${rec.rank}"
            data-model="${esc(rec.model_version)}"
            data-event="visited"
            onclick="feedback(this)">visited</button>
          <button class="action-btn"
            data-place="${esc(rec.place_id)}"
            data-rank="${rec.rank}"
            data-model="${esc(rec.model_version)}"
            data-event="dismissed"
            onclick="feedback(this)">dismiss</button>
        </div>
      </div>
    </div>
  `).join('');
}


async function feedback(btn) {
  const { place, rank, model, event: eventType } = btn.dataset;
  try {
    await fetch(API + '/feedback', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        session_id:    SESSION,
        place_id:      place,
        rank_shown:    parseInt(rank),
        model_version: model,
        event_type:    eventType,
        user_id:       'web_user',
      }),
    });
    if (eventType === 'saved')     btn.classList.add('saved');
    if (eventType === 'dismissed') btn.classList.add('dismissed');
    toast(eventType === 'dismissed' ? 'dismissed' : eventType + ' ✓');
  } catch {}
}


async function runCompare() {
  const query = document.getElementById('compare-query').value.trim();
  if (!query) return;

  const cols = document.getElementById('compare-cols');
  cols.innerHTML = `<div class="compare-col" style="color:var(--text-muted);font-size:12px;grid-column:1/-1;border-right:none">comparing...</div>`;

  const fetches = COMPARE_MODELS.map(m =>
    fetch(API + '/rank', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        query,
        user_profile: 'neighborhood_explorer',
        top_k: 5,
        model_version: m,
        freshness: 0,
        random_seed: 2026,
      }),
    }).then(r => r.json()).catch(() => null)
  );

  const results = await Promise.all(fetches);

  cols.innerHTML = COMPARE_MODELS.map((m, i) => {
    const data = results[i];
    const recs = data?.recommendations ?? [];
    const label = m.replace(/_v1$/, '').replace(/_/g, ' ');

    if (!recs.length) {
      return `<div class="compare-col">
        <div class="compare-col-label">${esc(label)}</div>
        <div style="font-size:12px;color:var(--text-muted);padding-top:14px">No results</div>
      </div>`;
    }

    return `<div class="compare-col">
      <div class="compare-col-label">${esc(label)}</div>
      ${recs.map(rec => `
        <div class="compare-row">
          <div class="compare-rank">${pad2(rec.rank)}</div>
          <div class="compare-name">${esc(rec.name)}</div>
          <div class="compare-meta">${esc(rec.normalized_place_type)} &middot; ${rec.travel_minutes}m</div>
          <div class="compare-score">${Number(rec.score).toFixed(4)}</div>
        </div>
      `).join('')}
    </div>`;
  }).join('');
}


async function loadMetrics() {
  const el = document.getElementById('metrics-body');
  el.innerHTML = '<div class="empty" style="text-align:left">Loading...</div>';
  try {
    const r = await fetch(API + '/metrics');
    if (!r.ok) throw new Error();
    const rows = await r.json();
    renderMetrics(rows, el);
  } catch {
    el.innerHTML = '<div class="empty" style="text-align:left;color:var(--text-muted)">Metrics unavailable. Start the API server first.</div>';
  }
}

function renderMetrics(rows, el) {
  if (!rows.length) {
    el.innerHTML = '<div class="empty" style="text-align:left">No metrics data found.</div>';
    return;
  }

  const cols = [
    { key: 'recall_at_10', label: 'Recall@10' },
    { key: 'ndcg_at_10',   label: 'NDCG@10' },
    { key: 'mrr_at_10',    label: 'MRR@10' },
    { key: 'coverage',     label: 'Coverage' },
    { key: 'novelty',      label: 'Novelty' },
  ].filter(c => rows[0]?.[c.key] !== undefined);

  const maxes = {};
  cols.forEach(c => {
    maxes[c.key] = Math.max(...rows.map(r => parseFloat(r[c.key]) || 0), 0.001);
  });

  el.innerHTML = `
    <div class="metrics-section">
      <div class="section-label">Model performance</div>
      <table class="metrics-table">
        <thead>
          <tr>
            <th>Model</th>
            ${cols.map(c => `<th>${c.label}</th>`).join('')}
          </tr>
        </thead>
        <tbody>
          ${rows.map(row => `
            <tr>
              <td>${esc(row.model_name)}</td>
              ${cols.map(c => {
                const v   = parseFloat(row[c.key]) || 0;
                const pct = Math.round((v / maxes[c.key]) * 100);
                return `<td>
                  <div class="bar-cell">
                    <div class="bar-track">
                      <div class="bar-fill" style="width:${pct}%"></div>
                    </div>
                    <span class="bar-num">${v.toFixed(3)}</span>
                  </div>
                </td>`;
              }).join('')}
            </tr>
          `).join('')}
        </tbody>
      </table>
    </div>
  `;
}


function esc(s) {
  return String(s ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function pad2(n) {
  return String(n).padStart(2, '0');
}

function parseTags(raw) {
  if (!raw) return [];
  return String(raw).split(/[|,]/).map(t => t.trim()).filter(Boolean);
}

function randomSeed() {
  const buf = new Uint32Array(1);
  crypto.getRandomValues(buf);
  return buf[0];
}

function toast(msg) {
  const el = document.getElementById('toast');
  el.textContent = msg;
  el.classList.add('show');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.remove('show'), 2000);
}

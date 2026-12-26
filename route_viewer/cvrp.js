// Second page of the explorer: plain CVRP (N = 20..70) and two large classical scenes, with the time limit as a parameter.
// Data: data/streets_<city>.json (street segments, once per city) and data/cvrp/<city>_N<N>_i<k>.json (one scene = one instance, all methods and limits).
// Routes are stored as signed street-segment ids (id*2 + 1 = driven against the stored direction); see build_cvrp.py.
const cities = [['almaty', 'Almaty', 'KAZAKHSTAN'], ['newyork', 'New York', 'USA'], ['london', 'London', 'UNITED KINGDOM'], ['tokyo', 'Tokyo', 'JAPAN']];
const colors = ['#1673c9', '#00a27c', '#a14bca', '#e5a015', '#4765ae', '#168391', '#8467c9', '#9a821f', '#24a4b3', '#b27925', '#68a023', '#075dbe', '#7d4aab', '#777f23', '#856d35', '#26776c', '#7062b5', '#c39026'];
const names = { ae: 'Fixstars Amplify AE', sqbm: 'Toshiba SQBM+', ortools: 'OR-Tools · GLS', hgs: 'HGS · PyVRP',
  ae_dec: 'AE · decomposition', sqbm_dec: 'SQBM+ · decomposition', hgs_dec: 'HGS · decomposition', ortools_dec: 'OR-Tools · decomposition' };
const kinds = { ae: 'annealer', sqbm: 'annealer', ortools: 'classic', hgs: 'classic', ae_dec: 'dec', sqbm_dec: 'dec', hgs_dec: 'dec', ortools_dec: 'dec' };
const PIECE = 30;                               // customers per sub-problem of the decomposition (run_decomp.py)
const QUBO_LIMIT = 16000;                       // sparse-model limit of the free Fixstars plan (the experiments' constraint)
const $ = s => document.querySelector(s), grid = $('#grid');
const streetsCache = {}, sceneCache = {};
let index = null, maps = [], progress = 0, playing = true, last = 0, lastDraw = 0, syncing = false, renderToken = 0;

const collection = features => ({ type: 'FeatureCollection', features });
const feature = (geometry, properties = {}) => ({ type: 'Feature', geometry, properties });
const fmt = (x, d = 1) => x.toLocaleString('en-US', { minimumFractionDigits: d, maximumFractionDigits: d });
const metric = (label, value, unit = '') => `<div class="metric"><small>${label}</small><b>${value} <span>${unit}</span></b></div>`;

// ---------------------------------------------------------------- data
async function getJson(url) { const r = await fetch(url); if (!r.ok) throw Error(url); return r.json(); }
async function streets(city) {
  if (!streetsCache[city]) streetsCache[city] = getJson(`data/streets_${city}.json`).then(d => {
    const q = d.q;
    d.segs = d.segments.map(s => { let x = s[1], y = s[2]; const c = [[x / q, y / q]]; for (let i = 3; i < s.length; i += 2) { x += s[i]; y += s[i + 1]; c.push([x / q, y / q]); } return { len: s[0], c }; });
    return d;
  });
  return streetsCache[city];
}
async function scene(city, size, instance) {
  const key = `${city}_N${size}_i${instance}`;
  if (!sceneCache[key]) sceneCache[key] = getJson(`data/cvrp/${key}.json`);
  return sceneCache[key];
}
function routeCoords(st, ids) {
  const out = [];
  for (const v of ids) { let c = st.segs[v >> 1].c; if (v & 1) c = c.slice().reverse(); for (let i = out.length ? 1 : 0; i < c.length; i++) out.push(c[i]); }
  return out;
}
const pick = (sc, method, seconds) => sc.solutions.find(s => s.method === method && s.seconds === seconds);
const bestKnown = sc => sc.best_known_m;
const gapOf = (sc, s) => { if (!(s && s.length_m)) return null; const g = 100 * (s.length_m / bestKnown(sc) - 1); return Math.abs(g) < 0.005 ? 0 : g; };   // no «-0,00 %» from rounding noise

// ---------------------------------------------------------------- state from the controls
const methodList = size => size >= 200 ? ['hgs', 'ortools', 'ae_dec', 'sqbm_dec', 'hgs_dec', 'ortools_dec'] : ['ae', 'sqbm', 'ortools', 'hgs'];
// Large scenes: 60 s = one monolithic run; the other two columns are the TOTAL sub-problem time of the decomposition (10 s per job): after the partition, after the refine steps.
function times(size) { if (size < 200) return [1, 2, 5, 10]; const p = Math.round(size / PIECE); return [60, p * 10, p * 20]; }
const timesFor = (size, method) => size < 200 ? times(size) : method.endsWith('_dec') ? times(size).slice(1) : [times(size)[0]];
function specLabel(spec, size) {
  if (!spec.method.endsWith('_dec')) return `${names[spec.method]} · ${spec.seconds} s`;
  return `${names[spec.method]} · ${spec.seconds === Math.round(size / PIECE) * 10 ? 'partition' : 'refinement'} · ${spec.seconds} s`;
}
function setOptions(el, values, label, keep) {
  const old = keep ?? el.value; el.innerHTML = '';
  for (const v of values) { const o = document.createElement('option'); o.value = v; o.textContent = label(v); el.append(o); }
  if (values.map(String).includes(String(old))) el.value = old;
}
function state() {
  const size = Number($('#size').value), city = $('#city').value;
  return { city, size, instance: Number($('#instance').value), a: { method: $('#methodA').value, seconds: Number($('#timeA').value) },
    b: $('#methodB').value === 'none' ? null : { method: $('#methodB').value, seconds: Number($('#timeB').value) }, compare: city !== 'all' && $('#methodB').value !== 'none' };
}
function syncTimes() {
  const size = Number($('#size').value);
  for (const [m, t] of [['#methodA', '#timeA'], ['#methodB', '#timeB']]) {
    const ts = timesFor(size, $(m).value); setOptions($(t), ts, v => `${v} s`);
    if (!ts.includes(Number($(t).value))) $(t).value = ts[ts.length - 1];
  }
  $('#timeB').disabled = $('#city').value === 'all' || $('#methodB').value === 'none';
}
function syncControls() {
  const city = $('#city').value;
  const available = city === 'all' ? [20, 30, 50, 70, 200, 500] : Object.keys(index[city].scenes).map(Number);
  setOptions($('#size'), available, v => v >= 200 ? `${v} · large scene` : `${v} customers`);
  const sizeNow = Number($('#size').value), list = methodList(sizeNow);
  const instances = city === 'all' ? [0, 1, 2, 3, 4, 5, 6, 7] : index[city].scenes[sizeNow];
  setOptions($('#instance'), sizeNow >= 200 ? [0] : instances, v => `No. ${v}`);
  const prevB = $('#methodB').value;
  setOptions($('#methodA'), list, v => names[v]);
  setOptions($('#methodB'), [...list, 'none'], v => v === 'none' ? 'Turn off comparison' : names[v]);
  if (prevB !== 'none' && !list.includes(prevB)) $('#methodB').value = sizeNow >= 200 ? 'ortools' : 'hgs';
  if ($('#methodB').value === $('#methodA').value && prevB !== 'none') $('#methodB').value = list.find(x => x !== $('#methodA').value);
  $('#methodB').disabled = city === 'all';
  syncTimes();
}

// ---------------------------------------------------------------- maps
function geometryOf(m) {
  const st = m.st, sol = m.sol;
  m.routes = sol && sol.paths ? sol.paths.map((p, i) => ({ coords: routeCoords(st, p), stops: sol.stops[i], i })) : [];
  const k = Math.cos(st.bounds[1] * Math.PI / 180);
  m.lengths = m.routes.map(r => { const segs = []; let total = 0; for (let i = 1; i < r.coords.length; i++) { const a = r.coords[i - 1], b = r.coords[i], d = Math.hypot((b[0] - a[0]) * k * 111320, (b[1] - a[1]) * 110540); segs.push(d); total += d; } return { segs, total }; });
}
function routeFeatures(m) { return collection(m.routes.filter(r => $('#route').value === 'all' || Number($('#route').value) === r.i).map(r => feature({ type: 'LineString', coordinates: r.coords }, { color: colors[r.i % colors.length] }))); }
function sharedFeatures(m) {
  if (!m.sol || !m.sol.paths) return collection([]);
  const use = new Map(); for (const p of m.sol.paths) for (const id of new Set(p.map(v => v >> 1))) use.set(id, (use.get(id) || 0) + 1);
  return collection([...use].filter(([, n]) => n >= 2).map(([id, n]) => feature({ type: 'LineString', coordinates: m.st.segs[id].c }, { vehicles: n })));
}
function pointFeatures(m) { return collection(m.sc.nodes.map((p, i) => feature({ type: 'Point', coordinates: p }, { depot: i === 0 }))); }
function vehicleFeatures(m) {
  return collection(m.routes.filter(r => r.coords.length > 1 && ($('#route').value === 'all' || Number($('#route').value) === r.i)).map(r => {
    const L = m.lengths[r.i], pts = r.coords; let goal = L.total * progress, j = 0;
    while (j < L.segs.length - 1 && goal > L.segs[j]) { goal -= L.segs[j]; j++; }
    const a = pts[j], b = pts[Math.min(j + 1, pts.length - 1)], f = L.segs[j] ? goal / L.segs[j] : 0;
    return feature({ type: 'Point', coordinates: [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f] }, { color: colors[r.i % colors.length] });
  }));
}
function refresh(m) { if (!m.map.getSource('routes')) return; m.map.getSource('routes').setData(routeFeatures(m)); m.map.getSource('shared-streets').setData(sharedFeatures(m)); m.map.getSource('vehicles').setData(vehicleFeatures(m)); }
function fit(m) { const b = m.st.bounds; m.map.fitBounds([[b[0], b[1]], [b[2], b[3]]], { padding: 55, pitch: 35, duration: 800 }); }
function setupMap(m) {
  const b = m.st.bounds, map = m.map = new maplibregl.Map({ container: m.el, style: 'https://tiles.openfreemap.org/styles/liberty', center: [(b[0] + b[2]) / 2, (b[1] + b[3]) / 2], zoom: 13, pitch: 35, bearing: -12, attributionControl: { compact: true } });
  map.addControl(new maplibregl.NavigationControl({ visualizePitch: true }), 'top-right');
  map.addControl(new maplibregl.FullscreenControl({ container: m.card }), 'top-right');
  map.on('move', () => { if (syncing || !state().compare || maps.length !== 2) return; const o = maps.find(x => x !== m); if (!o || !o.map) return; syncing = true; o.map.jumpTo({ center: map.getCenter(), zoom: map.getZoom(), bearing: map.getBearing(), pitch: map.getPitch() }); syncing = false; });
  map.on('style.load', () => {
    m.status.hidden = !m.message; if (m.message) m.status.textContent = m.message;
    const style = map.getStyle(), symbol = (style.layers.find(l => l.type === 'symbol' && l.layout && l.layout['text-field']) || {}).id;
    for (const l of style.layers.filter(l => l.type === 'fill-extrusion')) map.setLayoutProperty(l.id, 'visibility', 'none');
    if (map.getLayer('building')) map.setLayoutProperty('building', 'visibility', 'none');
    map.addSource('study-buildings', { type: 'geojson', data: `data/buildings_${m.id}.geojson`, tolerance: 0, maxzoom: 14, attribution: '© OpenStreetMap contributors · OpenFreeMap' });
    map.addLayer({ id: 'study-buildings-overview', source: 'study-buildings', type: 'fill-extrusion', maxzoom: 14, paint: { 'fill-extrusion-color': '#8caec1', 'fill-extrusion-height': ['coalesce', ['get', 'height'], 0], 'fill-extrusion-base': ['coalesce', ['get', 'base'], 0], 'fill-extrusion-opacity': 0.8 } }, symbol);
    if (map.getSource('openmaptiles')) map.addLayer({ id: 'research-buildings-3d', source: 'openmaptiles', 'source-layer': 'building', type: 'fill-extrusion', minzoom: 14, filter: ['!', ['has', 'hide_3d']], paint: { 'fill-extrusion-color': '#79a5be', 'fill-extrusion-height': ['coalesce', ['get', 'render_height'], ['get', 'height'], 5], 'fill-extrusion-base': ['coalesce', ['get', 'render_min_height'], 0], 'fill-extrusion-opacity': 0.72 } }, symbol);
    map.addSource('study-streets', { type: 'geojson', data: collection(m.st.segs.map(s => feature({ type: 'LineString', coordinates: s.c }))) });
    map.addLayer({ id: 'study-streets-detail', source: 'study-streets', type: 'line', maxzoom: 14, paint: { 'line-color': '#8d9b9d', 'line-opacity': 0.4, 'line-width': ['interpolate', ['linear'], ['zoom'], 10, 0.35, 14, 1] } }, symbol);
    map.addSource('routes', { type: 'geojson', data: routeFeatures(m) }); map.addSource('shared-streets', { type: 'geojson', data: sharedFeatures(m) });
    map.addSource('stops', { type: 'geojson', data: pointFeatures(m) }); map.addSource('vehicles', { type: 'geojson', data: vehicleFeatures(m) });
    const round = { 'line-cap': 'round', 'line-join': 'round' }, vis = $('#shared').checked ? 'visible' : 'none';
    map.addLayer({ id: 'route-casing', type: 'line', source: 'routes', layout: round, paint: { 'line-color': '#fff', 'line-opacity': 0.9, 'line-width': ['interpolate', ['linear'], ['zoom'], 11, 3, 16, 7] } });
    map.addLayer({ id: 'route-lines', type: 'line', source: 'routes', layout: round, paint: { 'line-color': ['get', 'color'], 'line-opacity': 0.92, 'line-width': ['interpolate', ['linear'], ['zoom'], 11, 2, 16, 4.8] } });
    map.addLayer({ id: 'shared-casing', type: 'line', source: 'shared-streets', layout: { ...round, visibility: vis }, paint: { 'line-color': '#ffffff', 'line-opacity': 0.95, 'line-width': ['interpolate', ['linear'], ['zoom'], 11, 4, 16, 9] } });
    map.addLayer({ id: 'shared-lines', type: 'line', source: 'shared-streets', layout: { ...round, visibility: vis }, paint: { 'line-color': '#df1732', 'line-opacity': 0.95, 'line-width': ['interpolate', ['linear'], ['get', 'vehicles'], 2, 2.6, 5, 6] } });
    map.addLayer({ id: 'customers', type: 'circle', source: 'stops', filter: ['==', ['get', 'depot'], false], paint: { 'circle-radius': ['interpolate', ['linear'], ['zoom'], 11, 2, 16, 4], 'circle-color': '#17324a', 'circle-stroke-width': 1.2, 'circle-stroke-color': '#fff' } });
    map.addLayer({ id: 'depot', type: 'circle', source: 'stops', filter: ['==', ['get', 'depot'], true], paint: { 'circle-radius': 7, 'circle-color': '#f4bf48', 'circle-stroke-color': '#fff', 'circle-stroke-width': 2 } });
    map.addLayer({ id: 'vehicles', type: 'circle', source: 'vehicles', paint: { 'circle-radius': 5, 'circle-color': ['get', 'color'], 'circle-stroke-color': '#fff', 'circle-stroke-width': 2 } });
    fit(m);
  });
  map.on('error', e => { if (!e.sourceId && !map.isStyleLoaded()) { m.status.hidden = false; m.status.textContent = 'Could not load the map. Check your internet connection and access to OpenFreeMap.'; console.error(e.error); } });
}

// ---------------------------------------------------------------- cards
function details(m) {
  const { sc, sol, spec } = m, kind = kinds[spec.method], limit = spec.seconds;
  if (!sol) return annealerMessage(sc, spec) || (kind === 'dec' ? 'No record for this decomposition yet: the run was not completed or has not been started.' : 'No record for this method and limit.');
  if (kind === 'dec') {
    const machine = spec.method.startsWith('ae') || spec.method.startsWith('sqbm');
    const refined = sol.stage === 'refined', stages = refined ? `, then <b>${sol.steps}</b> refinement steps on neighboring routes (<b>${sol.accepted}</b> accepted)` : '';
    const note = machine ? `Each sub-problem is a plain CVRP solved with the same direct QUBO as in the main experiment (up to <b>${sol.max_bits.toLocaleString('en-US')}</b> bits; the free plan accepts 8,000 bits for a dense model).${sol.fallbacks ? ` In <b>${sol.fallbacks}</b> sub-problems the machine returned no feasible solution; OR-Tools solved them.` : ''}` : 'Control: the same pipeline, with the sub-problems solved by a classical solver on CPU.';
    return `<b>${sol.pieces}</b> sub-problems of ≈${sol.piece_size} customers${stages}. 10 s jobs: <b>${sol.cloud_jobs}</b>. ${note}<details><summary>Data source</summary><code>experiments/cities_cvrp/${m.id}/decomp/${spec.method.replace('_dec', '')}_N${sc.size}.jsonl</code></details>`;
  }
  if (kind === 'annealer') {
    if (!sol.routes_ok) return `None of the <b>${sol.candidates}</b> candidates became feasible after repair: no solution. This is a result of the method, not missing data.`;
    const found = sol.found_at_s != null ? ` · best found at <b>${fmt(sol.found_at_s, 2)} s</b> of ${limit}` : '';
    return `Candidates: <b>${sol.candidates}</b>${found}. ${sol.raw_feasible ? 'The best candidate is feasible without repair.' : 'The best candidate was obtained by classical repair.'}<details><summary>Data source</summary><code>${sol.source}</code></details>`;
  }
  const logged = sol.logged_m != null && Math.abs(sol.logged_m / sol.length_m - 1) > 5e-4 ? `<br>In the experiment tables for this limit: <b>${fmt(sol.logged_m / 1000, 2)} km</b>. The solver is time-limited, so a re-run on another processor gives a slightly different result.` : '';
  return `${sol.source === 'large scene' ? 'Large scene: one instance, solver with a 60 s limit.' : sol.source.startsWith('re-run') ? 'Routes obtained by a re-run that saves the routes (cloud CPU).' : 'Reference HGS run; routes saved in the log.'}${logged}<details><summary>Data source</summary><code>${sol.source}</code></details>`;
}
function cardFoot(m) {
  const { sc, sol } = m;
  if (!sol || !sol.routes_ok) return metric('LENGTH', '—') + metric('VEHICLES', '—') + metric('GAP', '—') + metric('NETWORK COVERAGE', '—');
  const gap = gapOf(sc, sol), large = sc.size >= 200;
  return metric('LENGTH', fmt(sol.length_m / 1000, 2), 'KM') + metric('VEHICLES', sol.stops.length) + metric(large ? 'TO BEST MONOLITHIC' : 'TO BEST KNOWN', `${gap >= 0 ? '+' : ''}${fmt(gap, 2)}`, '%') + metric('NETWORK COVERAGE', fmt(100 * sol.unique_km / m.st.network_km, 1), '% OF STREETS');
}
function tagOf(m) {
  const { sol, spec } = m;
  if (!sol) return [m.sc.size >= 200 && kinds[spec.method] === 'annealer' ? 'NOT RUN' : 'NO DATA', true];
  if (kinds[spec.method] === 'dec') return [sol.stage === 'refined' ? 'DECOMPOSITION · REFINED' : 'DECOMPOSITION · PARTITION', false];
  if (kinds[spec.method] === 'annealer') return !sol.routes_ok ? ['NO FEASIBLE SOLUTION', true] : sol.raw_feasible ? ['FEASIBLE WITHOUT REPAIR', false] : ['REPAIR', true];
  return [sol.source === 'large scene' ? 'CLASSICAL · 60 S' : 'CLASSICAL', false];
}
function annealerMessage(sc, spec) {
  if (kinds[spec.method] !== 'annealer' || sc.size < 200) return null;
  return `The direct QUBO formulation for N = ${sc.size} needs ${sc.qubo_bits.toLocaleString('en-US')} bits; the plan limit is ${QUBO_LIMIT.toLocaleString('en-US')}. The annealers were not run on it directly; see the "decomposition" rows.`;
}

async function render() {
  const token = ++renderToken, S = state();
  for (const m of maps) m.map.remove(); maps = []; grid.innerHTML = '';
  grid.classList.toggle('single', S.city !== 'all' && !S.compare); grid.classList.toggle('paired', S.compare);
  const cs = cities.filter(([id]) => S.city === 'all' || id === S.city);
  const jobs = cs.flatMap(c => S.compare ? [[c, S.a], [c, S.b]] : [[c, S.a]]);
  const loaded = await Promise.all(jobs.map(async ([c, spec]) => { const id = c[0]; const sz = S.size; const inst = sz >= 200 ? 0 : S.instance; return [c, spec, await streets(id), await scene(id, sz, inst).catch(() => null)]; }));
  if (token !== renderToken) return;
  for (const [[id, name, country], spec, stt, sc] of loaded) {
    const card = document.createElement('article'); card.className = 'card';
    card.innerHTML = `<div class="card-head"><div><div class="city-id">${country} &nbsp; / &nbsp; N = ${S.size} &nbsp; / &nbsp; INSTANCE ${sc ? sc.instance : '—'}</div><div class="city-name">${name}</div><div class="method-name"></div></div><div class="card-actions"><button class="fit" type="button">Whole area ↗</button><span class="tag"></span></div></div><div class="map-wrap"><div class="map" aria-label="${name}: interactive map"></div><div class="map-status">Loading the city map…</div><div class="map-credit">© <a href="https://www.openstreetmap.org/copyright" target="_blank" rel="noopener">OpenStreetMap contributors</a> · <a href="https://openfreemap.org/" target="_blank" rel="noopener">OpenFreeMap</a></div></div><div class="card-foot"></div><div class="details"></div>`;
    grid.append(card);
    const sol = sc ? pick(sc, spec.method, spec.seconds) : null;
    if (sol) sol.routes_ok = sol.stops.length > 0;
    const m = { id, st: stt, sc: sc || { nodes: [], solutions: [], size: S.size }, spec, sol, card, el: card.querySelector('.map'), status: card.querySelector('.map-status'), message: sc ? annealerMessage(sc, spec) : 'No data for this instance.' };
    maps.push(m); geometryOf(m);
    card.querySelector('.method-name').textContent = specLabel(spec, S.size);
    const [tag, warn] = tagOf(m); const tagEl = card.querySelector('.tag'); tagEl.textContent = tag; tagEl.classList.toggle('repair', warn);
    card.querySelector('.card-foot').innerHTML = sc ? cardFoot(m) : ''; card.querySelector('.details').innerHTML = sc ? details(m) : '';
    setupMap(m); card.querySelector('.fit').onclick = () => fit(m);
  }
  drawMatrix(); drawComparison();
}

// ---------------------------------------------------------------- matrix of one instance and comparison bars
async function drawMatrix() {
  const S = state(), el = $('#matrix');
  if (S.city === 'all') { el.innerHTML = '<div class="comparison-note">To see the table of all methods and time limits, select a single city.</div>'; return; }
  const sc = await scene(S.city, S.size, S.size >= 200 ? 0 : S.instance).catch(() => null);
  if (!sc) { el.innerHTML = ''; return; }
  const ts = times(S.size), methods = methodList(S.size), head = t => S.size >= 200 ? (t === 60 ? '60 s · whole' : `${t} s · ${t === Math.round(S.size / PIECE) * 10 ? 'partition' : 'refinement'}`) : `${t} s`;
  const cell = (method, t) => {
    const s = pick(sc, method, t), cls = ['cell'];
    if (S.a.method === method && S.a.seconds === t) cls.push('is-a'); if (S.b && S.b.method === method && S.b.seconds === t) cls.push('is-b');
    if (!s) return `<td class="${cls.join(' ')} empty" data-m="${method}" data-t="${t}">—</td>`;
    if (!s.stops.length) return `<td class="${cls.join(' ')} none" data-m="${method}" data-t="${t}" title="no feasible solution after repair">no solution</td>`;
    const g = gapOf(sc, s), level = Math.min(1, Math.log10(1 + Math.max(g, 0)) / 1.7);
    return `<td class="${cls.join(' ')}" data-m="${method}" data-t="${t}" style="--h:${level.toFixed(3)}">${S.size >= 200 ? fmt(s.length_m / 1000, 1) + ' km' : (g >= 0 ? '+' : '') + fmt(g, 1) + ' %'}</td>`;
  };
  el.innerHTML = `<div class="compare-head"><div><span class="compare-kicker">THIS INSTANCE · ${S.size >= 200 ? 'ROUTE LENGTH' : 'GAP TO BEST KNOWN HGS LENGTH'}</span><h2>Method × time limit</h2></div><div class="compare-delta">${S.size >= 200 ? '' : fmt(bestKnown(sc) / 1000, 2) + ' km'}<small>${S.size >= 200 ? 'best of the monolithic runs (HGS, OR-Tools, 60 s) — reference point' : 'best known length'}</small></div></div><table class="matrix"><thead><tr><th></th>${ts.map(t => `<th>${head(t)}</th>`).join('')}</tr></thead><tbody>${methods.map(mm => `<tr><th>${names[mm]}</th>${ts.map(t => cell(mm, t)).join('')}</tr>`).join('')}</tbody></table><div class="comparison-note">Click a cell for the left map (A), Shift + click for the comparison map (B). ${S.size >= 200 ? 'For decomposition the time is the sum of the limits of all sub-problems (10 s each); it is not one continuous solve.' : 'Each cell is a separate, independent run with that time limit, not a point on one annealing trajectory.'}</div>`;
  el.querySelectorAll('td.cell').forEach(td => td.onclick = e => {
    const method = td.dataset.m, t = td.dataset.t;
    if (e.shiftKey) { $('#methodB').value = method; syncTimes(); $('#timeB').value = t; $('#timeB').disabled = false; } else { $('#methodA').value = method; syncTimes(); $('#timeA').value = t; }
    progress = 0; playing = true; $('#play').textContent = 'Ⅱ'; render().then(routeOptions);
  });
}
function drawComparison() {
  const S = state(), target = $('#comparison');
  if (!S.compare || maps.length !== 2) { target.innerHTML = ''; return; }
  const [a, b] = maps, row = (m, id) => {
    if (!m.sol || !m.sol.routes_ok) return `<div class="metric-row"><div class="metric-row-label"><b>${specLabel(m.spec, m.sc.size)}</b><strong>—</strong></div><div class="objective-bar"></div><div class="metric-row-detail">no solution</div></div>`;
    const max = Math.max(...maps.map(x => x.sol && x.sol.routes_ok ? x.sol.length_m : 0)), w = m.sol.length_m / max * 100, gap = gapOf(m.sc, m.sol);
    return `<div class="metric-row"><div class="metric-row-label"><b>${specLabel(m.spec, m.sc.size)}</b><strong>${fmt(m.sol.length_m / 1000, 2)} km</strong></div><div class="objective-bar"><span class="distance-bar" style="width:${w}%"></span></div><div class="metric-row-detail">${gap >= 0 ? '+' : ''}${fmt(gap, 2)} % ${m.sc.size >= 200 ? 'to best monolithic' : 'to best known'} · ${m.sol.stops.length} vehicles · network coverage ${fmt(100 * m.sol.unique_km / m.st.network_km, 1)} %</div></div>`;
  };
  const ok = a.sol && a.sol.routes_ok && b.sol && b.sol.routes_ok, delta = ok ? (a.sol.length_m - b.sol.length_m) / 1000 : null;
  target.innerHTML = `<div class="compare-head"><div><span class="compare-kicker">SAME PROBLEM · INSTANCE ${a.sc.instance}</span><h2>Route length</h2></div><div class="compare-delta">${ok ? (delta > 0 ? '+' : '') + fmt(delta, 2) + ' km' : '—'}<small>length difference: first − second</small></div></div><div class="metric-bars">${row(a)}${row(b)}</div><div class="comparison-note">Maps are synchronized. Streets driven by two or more vehicles are highlighted in red (turn on the toggle). This describes the solutions; it is not measured congestion.</div>`;
}

// ---------------------------------------------------------------- animation and events
function tick(t) {
  if (last && playing) { progress = Math.min(1, progress + Math.min(t - last, 100) / 35000 * Number($('#speed').value)); if (progress >= 1) { playing = false; $('#play').textContent = '▶'; } }
  last = t;
  if (t - lastDraw > 100) { $('#progress').value = Math.round(progress * 1000); $('#percent').textContent = Math.round(progress * 100) + '%'; if (playing) for (const m of maps) if (m.map.getSource('vehicles')) m.map.getSource('vehicles').setData(vehicleFeatures(m)); lastDraw = t; }
  requestAnimationFrame(tick);
}
function routeOptions() {
  const el = $('#route'); el.innerHTML = '<option value="all">All vehicles</option>';
  const max = Math.max(0, ...maps.map(m => m.routes.length)); for (let i = 0; i < max; i++) { const o = document.createElement('option'); o.value = i; o.textContent = `Route ${i + 1}`; el.append(o); }
  el.disabled = state().compare || maps.length > 2;
}
function onChange() {
  progress = 0; playing = true; $('#play').textContent = 'Ⅱ'; syncControls();
  render().then(routeOptions);
}
$('#play').onclick = () => { if (progress >= 1) progress = 0; playing = !playing; $('#play').textContent = playing ? 'Ⅱ' : '▶'; };
$('#restart').onclick = () => { progress = 0; playing = true; $('#play').textContent = 'Ⅱ'; };
$('#progress').oninput = e => { progress = Number(e.target.value) / 1000; for (const m of maps) if (m.map.getSource('vehicles')) m.map.getSource('vehicles').setData(vehicleFeatures(m)); };
for (const id of ['#city', '#size', '#instance', '#timeA', '#timeB']) $(id).onchange = () => onChange();
for (const id of ['#methodA', '#methodB']) $(id).onchange = () => { syncTimes(); onChange(); };
$('#route').onchange = () => maps.forEach(refresh);
$('#shared').onchange = () => { for (const m of maps) for (const layer of ['shared-lines', 'shared-casing']) if (m.map.getLayer(layer)) m.map.setLayoutProperty(layer, 'visibility', $('#shared').checked ? 'visible' : 'none'); };
if (typeof maplibregl === 'undefined') grid.textContent = 'Could not load MapLibre. Check your internet connection.';
else getJson('data/cvrp/index.json').then(d => { index = d; setOptions($('#size'), [20, 30, 50, 70, 200, 500], v => v, 70); syncControls(); $('#timeA').value = 10; $('#timeB').value = 10; return render(); }).then(() => { routeOptions(); requestAnimationFrame(tick); }).catch(e => grid.textContent = 'Could not load the data: ' + e);

// Replay of one recorded STUDY-001 episode: bursty traffic, held-out episode 0, silent and quantized feedback.
// Every displayed quantity is read from data/bursty-e0.json, which showcase/export_episode.py writes from the
// simulator. Two things are display-only and labelled as such in the interface: the gap error scale, and the
// straight lines drawn for radio frames (the channel model has no node positions and no propagation delay).
{
'use strict'
const $ = (id) => document.getElementById(id)
const loadText = $('loadtext'), loadBar = document.querySelector('#loadbar i')
if (!window.THREE) {
  loadText.textContent = 'three.js r147 could not be loaded from cdn.jsdelivr.net. Check the connection and reload.'
  throw new Error('three.js did not load')
}
THREE.ColorManagement.legacyMode = false

// ---------- constants ---------------------------------------------------------------------------
const TYPES = [
  { name: 'Sensing data', color: '#257de0' },
  { name: 'Background data', color: '#f47230' },
  { name: 'Feedback broadcast', color: '#00b894' },
  { name: 'Request, grant, ack', color: '#f2a600' },
]
const ARMS = ['Silent', 'Quantized feedback']
const LANE_Z = [-1.7, 0, 1.7]
const MM0 = 2300                     // track position s = 2.3 m is drawn at x = 0
const X0 = -4.3, X1 = 5.0            // drawn extent of the lanes: from the first scenario zone (s = -2 m) on
const BODY = 0.72, SETBACK = 0.1     // body length and its distance behind the vehicle's reference point
const SPEEDS = [[1, '1×'], [0.1, '0.1×'], [0.01, '0.01×'], [0.001, '0.001×']]
const SPANS = [[10e3, '10 ms'], [20e3, '20 ms'], [50e3, '50 ms'], [100e3, '100 ms'], [200e3, '200 ms'], [500e3, '500 ms'], [4e6, '4 s']]
const SCALES = [1, 10, 50, 100]
const END = 4e6
// radio end points (antenna tips) of the fixed nodes; positions are schematic, the channel model has none
const NODES = { arbiter: [0.4, 2.47, -3.0], sink: [6.6, 1.74, -3.4], bg0: [-3.4, 1.36, -3.0], bg1: [-3.4, 1.36, 3.0], bg2: [3.4, 1.36, -3.0], bg3: [3.4, 1.36, 3.0] }
const FINISH = { // physically based surface parameters per part class
  floor: { roughness: 0.95 }, body: { roughness: 0.5, metalness: 0.1 }, panel: { roughness: 0.7 }, chassis: { roughness: 0.7, metalness: 0.2 },
  rubber: { roughness: 0.95 }, metal: { roughness: 0.32, metalness: 0.8 }, plastic: { roughness: 0.6 }, lens: { roughness: 0.12, metalness: 0.4 },
  device: { roughness: 0.45, metalness: 0.05 }, node: { roughness: 0.4, metalness: 0.6 }, strip: { roughness: 0.4 },
}
const LIGHTS = ['dark', 'dim', 'normal', 'bright']
const THEMES = {
  light: { floor: '#dfe2e5', minor: '#cdd2d7', major: '#aab1b9', lane: '#5f6770', body: '#ccd1d6', panel: '#b5bbc2', chassis: '#4e555d',
    rubber: '#25282c', metal: '#a7aeb6', plastic: '#7e8995', lens: '#1a1d21', device: '#d5d9dd', node: '#868e97', strip: '#eef1f4',
    select: '#1b1f24', ghost: '#3a4652', ink: '#1b1f24', ink2: '#5a636d', line: '#c5cad0', grid: 'rgba(27,31,36,0.08)',
    warm: 'rgba(27,31,36,0.05)', event: 'rgba(0,184,148,0.12)', well: '#ffffff',
    zones: { dark: '#a6acb3', dim: '#c1c6cb', normal: '#d8dce0', bright: '#eef0f2' }, hatch: 'rgba(27,31,36,0.28)', stripe: ['#8f959c', '#eceef0'] },
  dark: { floor: '#2a2e33', minor: '#353a40', major: '#4a5159', lane: '#a3abb4', body: '#8e959d', panel: '#788089', chassis: '#3a4047',
    rubber: '#131517', metal: '#80878f', plastic: '#5c6570', lens: '#0c0e10', device: '#9aa1a9', node: '#6f7780', strip: '#c3c9cf',
    select: '#e2e5e8', ghost: '#c3cad1', ink: '#e2e5e8', ink2: '#99a2ac', line: '#3a3f45', grid: 'rgba(226,229,232,0.09)',
    warm: 'rgba(226,229,232,0.05)', event: 'rgba(0,184,148,0.16)', well: '#1d2023',
    zones: { dark: '#1d2024', dim: '#272b30', normal: '#33383e', bright: '#454c53' }, hatch: 'rgba(226,229,232,0.3)', stripe: ['#17191c', '#5d646c'] },
}
const state = { t: 0, arm: 0, speed: 0.01, playing: true, view: 'iso', mag: 50, group: 0, span: 50e3,
  links: true, ghost: true, zones: true, labels: true, grid: true }
let P = THEMES.light

const fmt = (us, d = 3) => (us / 1000).toFixed(d)
const signed = (v, d) => (v < 0 ? '−' : '+') + Math.abs(v).toFixed(d)
const clamp = (v, a, b) => Math.min(b, Math.max(a, v))
const nodeName = (s) => s === 'arbiter' ? 'AP' : s === 'sink' ? 'Sink' : s.startsWith('bg') ? 'BG' + (+s.slice(2) + 1) : (s.startsWith('leader') ? 'L' : 'F') + (+s.slice(-1) + 1)
const txn = (id) => id.split('.')[0]
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`)
const isDark = () => { const t = document.documentElement.dataset.theme; return t ? t === 'dark' : matchMedia('(prefers-color-scheme: dark)').matches }
function rng(seed) { // mulberry32, for the illustrative image noise only
  return () => { seed |= 0; seed = seed + 0x6d2b79f5 | 0; let t = Math.imul(seed ^ seed >>> 15, 1 | seed); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296 }
}
function lastAtMost(sorted, value) { // index of the last element <= value, or -1
  let lo = 0, hi = sorted.length - 1, found = -1
  while (lo <= hi) { const mid = (lo + hi) >> 1; if (sorted[mid] <= value) { found = mid; lo = mid + 1 } else hi = mid - 1 }
  return found
}
function kin(segments, t) { // position mm, speed mm/s and acceleration mm/s² of a recorded vehicle at t µs
  let lo = 0, hi = segments.length - 1
  while (lo < hi) { const mid = (lo + hi + 1) >> 1; if (segments[mid][0] <= t) lo = mid; else hi = mid - 1 }
  const s = segments[lo], dt = (t - s[0]) / 1e6
  return [s[1] + s[2] * dt + 0.5 * s[3] * dt * dt, s[2] + s[3] * dt, s[3]]
}

// ---------- data --------------------------------------------------------------------------------
async function fetchRecords(url) {
  const res = await fetch(url)
  if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`)
  const total = +res.headers.get('content-length') || 0
  const reader = res.body.getReader(), parts = []
  let got = 0
  for (;;) {
    const { done, value } = await reader.read()
    if (done) break
    parts.push(value); got += value.length
    loadText.textContent = `${(got / 1048576).toFixed(2)} MB of records received`
    loadBar.style.width = (total ? got / total : 1 - Math.exp(-got / 9e5)) * 100 + '%'
  }
  const bytes = new Uint8Array(got)
  let at = 0
  for (const p of parts) { bytes.set(p, at); at += p.length }
  return JSON.parse(new TextDecoder().decode(bytes))
}

function buildModel(records) {
  const meta = records[0]
  const arms = meta.arms.map(() => ({ run: null, paths: [], ticks: [[], [], []], frames: [[], [], []], air: [] }))
  const zones = Array.from({ length: meta.groups }, () => [])
  for (const r of records) {
    if (Array.isArray(r)) {
      const a = arms[r[1]]
      if (r[0] === 'air') a.air.push(r)
      else if (r[0] === 'tick') a.ticks[r[2]][r[3]] = r
      else a.frames[r[2]][r[3]] = r
    } else if (r.kind === 'zone') zones[r.group].push(r)
    else if (r.kind === 'run') arms[meta.arms.indexOf(r.arm)].run = r
    else if (r.kind === 'path') arms[meta.arms.indexOf(r.arm)].paths[r.group * 2 + (r.role === 'leader' ? 0 : 1)] = r.segments
  }
  const tol = meta.tolerances, airtime = TYPES.map(() => [Infinity, 0])
  let maxQueue = 0, maxAge = 0
  for (const a of arms) {
    a.air.sort((p, q) => p[7] - q[7] || p[6] - q[6])
    a.start = Float64Array.from(a.air, (r) => r[7])
    a.reg = Float64Array.from(a.air, (r) => r[6])
    a.end = Float64Array.from(a.air, (r) => r[8])
    a.cat = Uint8Array.from(a.air, (r) => r[3] === 'feedback' ? 2 : r[3] === 'data' ? (r[4].startsWith('leader') ? 0 : 1) : 3)
    a.air.forEach((r, i) => { const d = a.end[i] - a.start[i], m = airtime[a.cat[i]]; m[0] = Math.min(m[0], d); m[1] = Math.max(m[1], d) })
    for (let i = 0; i < a.air.length; i++) { // unfinished work just before each frame starts, the frame on air included
      const j = lastAtMost(a.reg, a.start[i] - 1)
      if (j >= i) maxQueue = Math.max(maxQueue, a.end[j] - a.start[i] + 1)
    }
    a.cum = new Float64Array(meta.ticks + 1) // running J: stage costs of every group after warm-up
    for (let k = 0; k < meta.ticks; k++) {
      let c = 0
      for (let g = 0; g < meta.groups; g++) {
        const r = a.ticks[g][k]
        if (r[9] != null) maxAge = Math.max(maxAge, r[4] - r[9])
        if (k >= meta.warmup_ticks) c += (r[5] / tol.position_mm) ** 2 + (r[6] / tol.speed_mm_s) ** 2 + (r[7] / tol.control_mm_s2) ** 2
      }
      a.cum[k + 1] = a.cum[k] + c
    }
    a.events = Array.from({ length: meta.groups }, (_, g) => buildEvents(a, g))
    a.eventTimes = a.events.map((list) => Float64Array.from(list, (e) => e[0]))
  }
  return { meta, arms, zones, maxQueue, maxAge, airtime, count: records.length }
}

function buildEvents(a, g) { // what one leader-follower pair did, in time order, from the records alone
  const L = 'L' + (g + 1), F = 'F' + (g + 1), out = []
  for (const f of a.frames[g]) {
    const [, , , k, sample, , bin, , , , , , , , failed, published, delivered] = f
    out.push([sample, L, `Sample frame ${k}, bin ${bin}`])
    for (const [at, path] of published) out.push([at, L, `Result ready, frame ${k}, ${path} path`])
    for (const path of failed) out.push([sample, L, `Path ${path} failed, frame ${k}`])
    if (delivered != null) out.push([delivered, F, `Frame ${k} received, ${fmt(delivered - sample)} ms after sampling`])
  }
  for (const r of a.air) {
    const [, , id, type, src, rcv, reg, start, end, del, bytes, symbol, , frame] = r
    const dst = rcv[0]
    if (src === `leader${g}` && type === 'request') { out.push([reg, L, `Request queued, ${txn(id)}`]); out.push([start, L, `Request on air, ${txn(id)}`]) }
    else if (dst === `leader${g}` && type === 'grant') out.push([del, L, `Grant received, ${txn(id)}`])
    else if (src === `leader${g}` && type === 'data') out.push([start, L, `Data on air, frame ${frame}, ${bytes} B, ends ${fmt(end)} ms`])
    else if (dst === `leader${g}` && type === 'ack') out.push([del, L, `Ack received, ${txn(id)}`])
    else if (dst === `leader${g}` && type === 'feedback') {
      out.push([reg, 'AP', `Feedback for ${L} queued`])
      out.push([del, L, `Feedback received, symbol ${symbol}, ${fmt(del - reg)} ms after queuing`])
    }
  }
  for (const r of a.ticks[g]) {
    const [, , , k, t, ep, , , , latest] = r
    out.push([t, F, latest == null ? `Control tick ${k}, no sample fused yet` : `Control tick ${k}, sample age ${fmt(t - latest, 1)} ms, e_p ${signed(ep, 3)} mm`])
  }
  return out.sort((p, q) => p[0] - q[0])
}

const sampleOffset = (g) => (2 * g + 1) * M.meta.period_us / (2 * M.meta.groups) | 0
function frameAt(arm, g, t) { // the latest sensing frame sampled at or before t
  const k = Math.floor((t - sampleOffset(g)) / M.meta.period_us)
  return k >= 0 ? M.arms[arm].frames[g][Math.min(k, M.meta.ticks - 1)] : null
}
const tickAt = (arm, g, t) => M.arms[arm].ticks[g][clamp(Math.floor(t / M.meta.period_us), 0, M.meta.ticks - 1)]
function backlog(a, t) { // unfinished work on the channel at t: time until it drains without new arrivals
  const last = lastAtMost(a.reg, t)
  return last >= 0 ? Math.max(0, a.end[last] - t) : 0
}
function runningJ(arm, t) {
  const k = clamp(Math.floor(t / M.meta.period_us) + 1, 0, M.meta.ticks), n = Math.max(0, k - M.meta.warmup_ticks) * M.meta.groups
  return n ? M.arms[arm].cum[k] / n : null
}

// ---------- boot --------------------------------------------------------------------------------
let M
const start = (saved) => {
  for (const key of Object.keys(state)) if (saved && typeof saved[key] === typeof state[key]) state[key] = saved[key]
  readLink()
  init().catch((error) => { loadText.textContent = 'Loading failed: ' + error.message; console.error(error) })
}
// A link can name a moment: ?t=190.42&run=quantized&view=iso&group=1&play=0 (t in ms, group from 1)
function readLink() {
  const q = new URLSearchParams(location.search), num = (k) => q.has(k) && Number.isFinite(+q.get(k)) ? +q.get(k) : null
  if (num('t') != null) state.t = clamp(num('t') * 1000, 0, END - 1)
  if (q.has('run')) state.arm = q.get('run') === 'quantized' ? 1 : 0
  if (['iso', 'top', 'side', 'follow'].includes(q.get('view'))) state.view = q.get('view')
  if (num('group') != null) state.group = clamp(Math.round(num('group')) - 1, 0, 2)
  if (num('span') != null && SPANS.some(([v]) => v === num('span') * 1000)) state.span = num('span') * 1000
  if (q.has('play')) state.playing = q.get('play') !== '0'
  if (['light', 'dark'].includes(q.get('theme'))) document.documentElement.dataset.theme = q.get('theme')
}
const PUBLISHED = 'https://johnnycn123.github.io/shared-channel-robot-control/showcase/'
function link() { // copies of this page elsewhere (such as a sandboxed preview) link to the published replay
  const q = new URLSearchParams({ t: fmt(state.t), run: state.arm ? 'quantized' : 'silent', view: state.view, group: String(state.group + 1), play: '0' })
  const here = /(^|\.)github\.io$|^(localhost|127\.0\.0\.1)$/.test(location.hostname) ? `${location.origin}${location.pathname}` : PUBLISHED
  return `${here}?${q}`
}
window.claude?.hot?.snapshot?.(() => ({ ...state }))
window.claude?.hot?.ready ? window.claude.hot.ready(start) : start(window.claude?.hot?.data ?? {})

async function init() {
  loadText.textContent = 'Reading episode records'
  M = buildModel(await fetchRecords('data/bursty-e0.json'))
  loadText.textContent = 'Building the scene'
  await new Promise((resolve) => setTimeout(resolve, 0))
  buildScene()
  bindUI()
  $('loading').remove()
  if (new URLSearchParams(location.search).has('debug')) window.showcase = { state, step: (ms = 16) => { prevNow -= ms; step(performance.now()) },
    look: (p, t) => { setView('iso'); persp.position.set(...p); controls.target.set(...t); controls.update(); dirty = true } }
  requestAnimationFrame(frame)
}

// ---------- scene -------------------------------------------------------------------------------
let renderer, labels, scene, persp, ortho, camera, controls
const mats = {}, vehicles = [], ghosts = [], themed = []
let grid, ruler, lanes, links, markers, apMat, followAt = new THREE.Vector3()

function canvasTexture(w, h, paint, srgb = true) {
  const c = document.createElement('canvas'); c.width = w; c.height = h
  paint(c.getContext('2d'), w, h)
  const t = new THREE.CanvasTexture(c)
  if (srgb) t.encoding = THREE.sRGBEncoding
  t.anisotropy = renderer.capabilities.getMaxAnisotropy()
  return t
}
const mat = (key) => (mats[key] ??= new THREE.MeshStandardMaterial({ color: P[key], envMapIntensity: 0.55, ...FINISH[key] }))
const lineMat = (key) => (mats['line-' + key] ??= new THREE.LineBasicMaterial({ color: P[key] }))
function add(geometry, material, x, y, z, parent = scene) {
  const m = new THREE.Mesh(geometry, material); m.position.set(x, y, z); m.castShadow = m.receiveShadow = true; parent.add(m); return m
}
const part = (geometry, key, x, y, z, parent) => add(geometry, typeof key === 'string' ? mat(key) : key, x, y, z, parent)
const box = (w, h, d) => new THREE.BoxGeometry(w, h, d)
const cyl = (r0, r1, h, n = 20) => new THREE.CylinderGeometry(r0, r1, h, n)
const fixed = (color, roughness = 0.5) => new THREE.MeshStandardMaterial({ color, roughness, envMapIntensity: 0.55 })
function segments(list, material, parent = scene) {
  const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(list, 3))
  const s = new THREE.LineSegments(g, material); parent.add(s); return s
}
function label(text, x, y, z, parent = scene, cls = 'lbl') {
  const div = document.createElement('div'); div.className = cls; div.textContent = text
  const o = new THREE.CSS2DObject(div); o.position.set(x, y, z); parent.add(o); return o
}

function buildScene() {
  P = THEMES[isDark() ? 'dark' : 'light']
  // ?capture keeps the last frame in the canvas, so a headless browser can take a still of a paused replay
  renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, preserveDrawingBuffer: new URLSearchParams(location.search).has('capture') })
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2))
  renderer.outputEncoding = THREE.sRGBEncoding
  renderer.setClearColor(0x000000, 0)
  renderer.shadowMap.enabled = true
  renderer.shadowMap.type = THREE.PCFSoftShadowMap
  $('stage').append(renderer.domElement)
  labels = new THREE.CSS2DRenderer()
  labels.domElement.style.cssText = 'position:absolute;inset:0;pointer-events:none'
  $('stage').append(labels.domElement)
  scene = new THREE.Scene()
  persp = new THREE.PerspectiveCamera(35, 1, 0.05, 200)
  ortho = new THREE.OrthographicCamera(-1, 1, 1, -1, -100, 200)
  camera = persp
  controls = new THREE.OrbitControls(persp, renderer.domElement)
  controls.screenSpacePanning = true
  controls.addEventListener('change', () => { dirty = true })
  scene.environment = neutralRoom()
  scene.add(new THREE.HemisphereLight(0xffffff, 0x8d949b, 0.55))
  const key = new THREE.DirectionalLight(0xffffff, 0.95); key.position.set(-5, 10, 6)
  key.castShadow = true
  key.shadow.mapSize.set(2048, 2048)
  Object.assign(key.shadow.camera, { left: -10, right: 10, top: 7, bottom: -7, near: 1, far: 30 })
  key.shadow.bias = -0.0004; key.shadow.normalBias = 0.015
  scene.add(key)
  buildFloor()
  buildLanes()
  buildNodes()
  buildStation()
  for (let g = 0; g < M.meta.groups; g++) { vehicles.push(makeVehicle(g, true), makeVehicle(g, false)); ghosts.push(makeGhost(g)) }
  buildLinks()
  applyTheme()
  const media = matchMedia('(prefers-color-scheme: dark)')
  media.addEventListener('change', applyTheme)
  new MutationObserver(applyTheme).observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] })
  const viewObserver = new ResizeObserver(resize)
  viewObserver.observe($('view'))
  resize()
  setView(state.view)
}

function neutralRoom() { // a grey room with soft overhead panels: even reflections for metal and plastic parts
  const room = new THREE.Scene(), pm = new THREE.PMREMGenerator(renderer)
  room.add(new THREE.Mesh(new THREE.BoxGeometry(30, 12, 30), new THREE.MeshBasicMaterial({ color: 0x6f757b, side: THREE.BackSide })))
  for (const [w, h, x, y, z, k] of [[16, 4, 0, 5.8, 0, 2.6], [6, 3, -14, 3, 0, 1.3], [6, 3, 12, 3, 9, 1.0]]) {
    const m = new THREE.Mesh(new THREE.PlaneGeometry(w, h), new THREE.MeshBasicMaterial({ color: new THREE.Color(k, k, k), side: THREE.DoubleSide }))
    m.position.set(x, y, z); m.lookAt(0, 0, 0); room.add(m)
  }
  const texture = pm.fromScene(room, 0.03).texture
  pm.dispose()
  return texture
}

function resize() {
  const w = $('view').clientWidth, h = $('view').clientHeight
  if (!w || !h) return
  renderer.setSize(w, h); labels.setSize(w, h)
  persp.aspect = w / h; persp.updateProjectionMatrix()
  fitOrtho()
  dirty = true
}
function fitOrtho() { // the whole floor plan, or the side elevation, fits the viewport at zoom 1
  const w = $('view').clientWidth, h = $('view').clientHeight, aspect = w / h
  const [width, height] = state.view === 'side' ? [4.8, 1.5] : [14.6, 8.4]
  const half = Math.max(height / 2, width / 2 / aspect)
  Object.assign(ortho, { left: -half * aspect, right: half * aspect, top: half, bottom: -half })
  ortho.updateProjectionMatrix()
}

function buildFloor() {
  add(new THREE.PlaneGeometry(16.4, 9.8), mat('floor'), -0.6, 0, 0).rotation.x = -Math.PI / 2
  const minor = [], major = []
  for (let i = -16; i <= 14; i++) { const x = i / 2; (i % 2 ? minor : major).push(x, 0.001, -4.5, x, 0.001, 4.5) }
  for (let i = -9; i <= 9; i++) { const z = i / 2; (i % 2 ? minor : major).push(-8, 0.001, z, 7, 0.001, z) }
  grid = new THREE.Group(); scene.add(grid)
  segments(minor, lineMat('minor'), grid); segments(major, lineMat('major'), grid)
  // track ruler along the front edge: a tick every 0.1 m of track position s, a number every metre
  ruler = new THREE.Group(); scene.add(ruler)
  const z = 2.45, ticks = []
  for (let k = Math.ceil((X0 + MM0 / 1000) * 10); k <= Math.floor((X1 + MM0 / 1000) * 10); k++) {
    const x = k / 10 - MM0 / 1000, len = k % 10 === 0 ? 0.16 : k % 5 === 0 ? 0.1 : 0.05
    ticks.push(x, 0.002, z, x, 0.002, z + len)
    if (k % 10 === 0) label(String(k / 10), x, 0.002, z + 0.3, ruler, 'lbl dim')
  }
  ticks.push(X0, 0.002, z, X1, 0.002, z)
  segments(ticks, lineMat('lane'), ruler)
  label('track position s [m]', X1 + 0.9, 0.002, z + 0.3, ruler, 'lbl dim')
}

function buildLanes() {
  lanes = { zones: [], stripes: null }
  const length = X1 - X0, mid = (X0 + X1) / 2
  mats.stripe = new THREE.MeshLambertMaterial()
  for (let g = 0; g < M.meta.groups; g++) {
    const z = LANE_Z[g]
    const zone = add(new THREE.PlaneGeometry(length, 1.2), new THREE.MeshLambertMaterial(), mid, 0.002, z)
    zone.rotation.x = -Math.PI / 2; lanes.zones.push(zone)
    add(new THREE.PlaneGeometry(length, 0.2), mats.stripe, mid, 0.003, z).rotation.x = -Math.PI / 2
    segments([X0, 0.004, z - 0.6, X1, 0.004, z - 0.6, X0, 0.004, z + 0.6, X1, 0.004, z + 0.6], lineMat('lane'))
    label(`G${g + 1}`, X0 - 0.3, 0.002, z, scene, 'lbl dim')
  }
}

function paintLanes() { // theme-dependent textures: light class per zone, hatch for high noise, the 32 mm stripes
  const length = X1 - X0
  lanes.zones.forEach((zone, g) => {
    zone.material.map?.dispose()
    zone.material.map = canvasTexture(2048, Math.round(2048 * 1.2 / length), (x, w, h) => { // square texels on the floor
      const px = (mm) => ((mm - MM0) / 1000 - X0) / length * w
      x.fillStyle = P.zones.normal; x.fillRect(0, 0, w, h)
      M.zones[g].forEach((z, i) => {
        const a = clamp(px(z.start_mm), 0, w), b = clamp(px(M.zones[g][i + 1]?.start_mm ?? 1e9), 0, w)
        if (b <= a) return
        x.fillStyle = P.zones[z.light]; x.fillRect(a, 0, b - a, h)
        if (z.noise === 'noisy') {
          x.save(); x.beginPath(); x.rect(a, 0, b - a, h); x.clip()
          x.strokeStyle = P.hatch; x.lineWidth = 2; x.beginPath()
          for (let s = a - h; s < b; s += 18) { x.moveTo(s, h); x.lineTo(s + h, 0) }
          x.stroke(); x.restore()
        }
        x.fillStyle = P.lane; x.fillRect(a, 0, 2, h)
      })
    })
    zone.material.needsUpdate = true
  })
  mats.stripe.map?.dispose()
  mats.stripe.map = canvasTexture(64, 4, (x) => { x.fillStyle = P.stripe[1]; x.fillRect(0, 0, 64, 4); x.fillStyle = P.stripe[0]; x.fillRect(0, 0, 32, 4) })
  mats.stripe.map.wrapS = THREE.RepeatWrapping
  mats.stripe.map.repeat.set(length / 0.032, 1)
  mats.stripe.needsUpdate = true
}

function buildNodes() {
  // access point and arbiter: floor stand, mast, bracket, enclosure with two dipoles and a channel-state lamp
  const [ax, ay, az] = NODES.arbiter, top = ay - 0.22
  part(cyl(0.17, 0.19, 0.025, 32), 'chassis', ax, 0.0125, az)
  part(cyl(0.028, 0.028, top - 0.05, 16), 'node', ax, (top - 0.05) / 2 + 0.025, az)
  part(box(0.07, 0.12, 0.09), 'chassis', ax, top - 0.04, az + 0.02)
  part(box(0.32, 0.07, 0.24), 'device', ax, top + 0.035, az + 0.05)
  part(box(0.3, 0.004, 0.22), 'panel', ax, top + 0.072, az + 0.05)
  for (const s of [-1, 1]) {
    part(cyl(0.012, 0.012, 0.02, 10), 'chassis', ax + s * 0.11, top + 0.08, az + 0.05)
    const dipole = part(cyl(0.0075, 0.0075, 0.17, 8), 'rubber', ax + s * 0.12, top + 0.17, az + 0.05)
    dipole.rotation.z = -s * 0.12
  }
  apMat = new THREE.MeshBasicMaterial({ color: P.node, toneMapped: false })
  add(box(0.12, 0.014, 0.004), apMat, ax, top + 0.035, az + 0.172).castShadow = false
  label('AP / arbiter', ax, ay + 0.3, az)
  // background stations: wireless terminals on posts, screen towards the lanes
  for (let i = 0; i < 4; i++) {
    const [x, y, z] = NODES['bg' + i], toward = z < 0 ? 1 : -1, head = y - 0.25
    part(cyl(0.13, 0.15, 0.02, 24), 'chassis', x, 0.01, z)
    part(cyl(0.026, 0.026, head - 0.1, 12), 'node', x, (head - 0.1) / 2 + 0.02, z)
    const unit = new THREE.Group(); unit.position.set(x, head, z); unit.rotation.x = toward * 0.26; scene.add(unit)
    part(box(0.3, 0.22, 0.07), 'device', 0, 0, 0, unit)
    part(box(0.24, 0.15, 0.004), 'lens', 0, 0.01, toward * 0.0365, unit)
    part(box(0.07, 0.03, 0.03), 'chassis', 0.1, 0.125, 0, unit)
    part(cyl(0.005, 0.005, 0.14, 6), 'rubber', 0.1, 0.2, 0, unit)
    label('BG' + (i + 1), x, y + 0.25, z)
  }
  // sink: a 19-inch rack cabinet with equipment units, vents and a roof antenna
  const [sx, sy, sz] = NODES.sink, height = sy - 0.2
  part(box(0.6, height, 0.62), 'chassis', sx, height / 2, sz)
  for (let u = 0; u < 9; u++) part(box(0.5, 0.075, 0.012), u % 3 ? 'device' : 'panel', sx, 0.2 + u * 0.13, sz + 0.312)
  for (let v = 0; v < 6; v++) part(box(0.42, 0.008, 0.006), 'rubber', sx, height - 0.08 - v * 0.022, sz + 0.312)
  part(cyl(0.014, 0.016, 0.03, 10), 'chassis', sx, height + 0.015, sz)
  part(cyl(0.005, 0.005, 0.16, 6), 'rubber', sx, height + 0.11, sz)
  label('Sink', sx, sy + 0.3, sz)
}

function buildStation() { // the assembly station the lanes lead to, with a docking slot per lane
  const x = X1 + 0.55, depth = 0.8
  part(box(depth, 0.7, 5.2), 'device', x, 0.35, 0)
  part(box(depth + 0.02, 0.04, 5.22), 'metal', x, 0.72, 0)
  for (const z of LANE_Z) {
    part(box(0.03, 0.3, 0.56), 'rubber', x - depth / 2 - 0.016, 0.2, z)
    for (const s of [-1, 1]) part(box(0.5, 0.03, 0.03), 'metal', x - depth / 2 - 0.25, 0.015, z + s * 0.3)
  }
  label('Assembly station', x, 1.05, 0, scene, 'lbl dim')
}

function wheel(parent, x, y, z, r, width, drive) { // a wheel that rolls about its axle, the z axis
  const w = new THREE.Group(); w.position.set(x, y, z); parent.add(w)
  part(cyl(r, r, width, 28), 'rubber', 0, 0, 0, w).rotation.x = Math.PI / 2
  if (drive) {
    part(cyl(r * 0.62, r * 0.62, width + 0.003, 20), 'metal', 0, 0, 0, w).rotation.x = Math.PI / 2
    part(box(r * 1.05, r * 0.16, width + 0.006), 'chassis', 0, 0, 0, w)
  }
  w.userData.r = r
  return w
}

const estop = [fixed('#d9b200', 0.5), fixed('#b3261e', 0.4)]
function makeVehicle(g, leader) {
  const root = new THREE.Group(); root.position.z = LANE_Z[g]; scene.add(root)
  const cx = -SETBACK - BODY / 2
  const frame = new THREE.Group(); frame.position.x = cx; root.add(frame) // body frame, origin at the body centre on the floor
  part(box(0.68, 0.06, 0.4), 'chassis', 0, 0.07, 0, frame)
  for (const s of [-1, 1]) part(box(0.62, 0.05, 0.012), 'chassis', 0, 0.085, s * 0.226, frame)
  const deck = box(BODY, 0.05, 0.48)
  part(deck, 'body', 0, 0.135, 0, frame)
  part(box(0.48, 0.004, 0.34), 'panel', -0.04, 0.162, 0, frame)
  for (const s of [-1, 1]) part(box(0.026, 0.055, 0.46), 'rubber', s * (BODY / 2 + 0.008), 0.085, 0, frame)
  for (const s of [-1, 1]) part(box(0.46, 0.008, 0.004), 'strip', 0, 0.12, s * 0.2405, frame)
  // differential drive: two driven wheels at mid-length, four casters at the corners
  const wheels = [wheel(frame, 0, 0.06, -0.205, 0.06, 0.034, true), wheel(frame, 0, 0.06, 0.205, 0.06, 0.034, true)]
  for (const x of [-0.27, 0.27]) for (const z of [-0.16, 0.16]) {
    part(box(0.03, 0.03, 0.022), 'metal', x, 0.05, z, frame)
    wheels.push(wheel(frame, x + 0.012, 0.022, z, 0.022, 0.016, false))
  }
  // safety laser scanners on two opposite corners
  for (const [x, z] of [[0.3, 0.18], [-0.3, -0.18]]) {
    part(cyl(0.034, 0.034, 0.05), 'chassis', x, 0.185, z, frame)
    part(cyl(0.0352, 0.0352, 0.016), 'lens', x, 0.19, z, frame)
  }
  part(cyl(0.022, 0.022, 0.012, 16), estop[0], -0.25, 0.166, 0.17, frame)
  part(cyl(0.016, 0.018, 0.016, 16), estop[1], -0.25, 0.18, 0.17, frame)
  part(cyl(0.012, 0.014, 0.02, 10), 'chassis', -0.26, 0.17, -0.17, frame)
  part(cyl(0.004, 0.004, 0.26, 6), 'rubber', -0.26, 0.31, -0.17, frame)
  const antenna = part(new THREE.SphereGeometry(0.009, 10, 8), 'rubber', -0.26, 0.44, -0.17, frame)
  const outline = new THREE.LineSegments(new THREE.EdgesGeometry(deck), lineMat('select'))
  outline.position.set(cx, 0.135, 0); outline.scale.setScalar(1.015); root.add(outline)
  // reference point: the follower's gap and the leader's camera are measured here
  segments([0, 0.003, -0.3, 0, 0.003, 0.3], lineMat('lane'), root)
  const v = { g, leader, root, wheels, antenna, outline, name: (leader ? 'leader' : 'follower') + g }
  if (!leader) { // a small load carrier on the deck
    const klt = new THREE.Group(); klt.position.set(-0.02, 0.16, 0); frame.add(klt)
    part(box(0.4, 0.15, 0.3), 'plastic', 0, 0.075, 0, klt)
    part(box(0.41, 0.012, 0.31), 'plastic', 0, 0.15, 0, klt)
    for (const s of [-1, 1]) for (const x of [-0.12, 0, 0.12]) part(box(0.012, 0.12, 0.008), 'plastic', x, 0.07, s * 0.152, klt)
    for (const s of [-1, 1]) part(box(0.006, 0.025, 0.09), 'lens', s * 0.201, 0.115, 0, klt)
  }
  if (leader) { // downward camera on a bracket that reaches the reference point
    part(box(SETBACK + 0.02, 0.02, 0.05), 'metal', -SETBACK / 2 + 0.01, 0.112, 0, root)
    part(box(0.05, 0.04, 0.06), 'chassis', 0, 0.092, 0, root)
    part(cyl(0.013, 0.013, 0.012, 16), 'lens', 0, 0.066, 0, root)
    const fov = [-0.08, -0.06, 0.08, -0.06, 0.08, 0.06, -0.08, 0.06] // 160 × 120 mm field of view at 0.5 mm/px
    const ring = []
    for (let i = 0; i < 4; i++) ring.push(fov[2 * i], 0.004, fov[2 * i + 1], fov[(2 * i + 2) % 8], 0.004, fov[(2 * i + 3) % 8])
    segments(ring, new THREE.LineBasicMaterial({ color: TYPES[0].color }), root)
    v.exposure = add(new THREE.PlaneGeometry(0.16, 0.12), new THREE.MeshBasicMaterial({ color: TYPES[0].color, transparent: true, opacity: 0.45, depthWrite: false }), 0, 0.005, 0, root)
    v.exposure.rotation.x = -Math.PI / 2; v.exposure.castShadow = v.exposure.receiveShadow = false
  }
  v.label = label(`${leader ? 'L' : 'F'}${g + 1}`, cx, 0.68, 0, root)
  return v
}

function makeGhost(g) { // the follower's estimate of its leader at the last control tick, as a dashed outline
  const root = new THREE.Group(); root.position.z = LANE_Z[g]; scene.add(root)
  mats.ghost ??= new THREE.LineDashedMaterial({ color: P.ghost, dashSize: 0.04, gapSize: 0.03 })
  const box = new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.BoxGeometry(BODY, 0.15, 0.48)), mats.ghost)
  box.computeLineDistances(); box.position.set(-SETBACK - BODY / 2, 0.15, 0); root.add(box)
  const tick = segments([0, 0.006, -0.36, 0, 0.006, 0.36], mats.ghost, root); tick.computeLineDistances()
  root.userData.label = label(`L${g + 1}, F${g + 1} estimate`, -SETBACK - BODY / 2, 0.42, 0, root, 'lbl dim')
  return root
}

function buildLinks() {
  const n = 600, geometry = new THREE.BufferGeometry()
  geometry.setAttribute('position', new THREE.BufferAttribute(new Float32Array(n * 6), 3).setUsage(THREE.DynamicDrawUsage))
  geometry.setAttribute('color', new THREE.BufferAttribute(new Float32Array(n * 8), 4).setUsage(THREE.DynamicDrawUsage))
  geometry.setDrawRange(0, 0)
  links = new THREE.LineSegments(geometry, new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, depthWrite: false }))
  links.frustumCulled = false; links.renderOrder = 2; links.userData.n = n; scene.add(links)
  const dot = canvasTexture(32, 32, (x) => { x.fillStyle = '#000'; x.beginPath(); x.arc(16, 16, 15, 0, 7); x.fill(); x.fillStyle = '#fff'; x.beginPath(); x.arc(16, 16, 11.5, 0, 7); x.fill() }, false)
  const mg = new THREE.BufferGeometry()
  mg.setAttribute('position', new THREE.BufferAttribute(new Float32Array(8 * 3), 3).setUsage(THREE.DynamicDrawUsage))
  mg.setAttribute('color', new THREE.BufferAttribute(new Float32Array(8 * 3), 3).setUsage(THREE.DynamicDrawUsage))
  mg.setDrawRange(0, 0)
  markers = new THREE.Points(mg, new THREE.PointsMaterial({ size: 10, sizeAttenuation: false, map: dot, vertexColors: true, transparent: true, depthTest: false }))
  markers.frustumCulled = false; markers.renderOrder = 3; scene.add(markers)
}

function applyTheme() {
  P = THEMES[isDark() ? 'dark' : 'light']
  for (const [key, m] of Object.entries(mats)) {
    const name = key.startsWith('line-') ? key.slice(5) : key
    if (P[name] && m.color) m.color.set(P[name])
  }
  apMat.color.set(P.node)
  paintLanes()
  dirty = true
}

// ---------- per-frame scene update --------------------------------------------------------------
const tmpA = new THREE.Vector3(), tmpB = new THREE.Vector3(), tmpC = new THREE.Color()
const typeColors = TYPES.map((t) => new THREE.Color(t.color))
const world = {}

function updateVehicles(t) {
  const a = M.arms[state.arm], gap = M.meta.gap_mm, exposure = M.meta.exposure_s * 1e6
  for (let g = 0; g < M.meta.groups; g++) {
    const L = kin(a.paths[2 * g], t), F = kin(a.paths[2 * g + 1], t)
    const ep = L[0] - F[0] - gap
    const leader = vehicles[2 * g], follower = vehicles[2 * g + 1]
    leader.root.position.x = (L[0] - MM0) / 1000
    follower.root.position.x = (L[0] - gap - state.mag * ep - MM0) / 1000
    const shown = state.view !== 'side' || g === state.group // the elevation shows the selected pair only
    for (const [v, s] of [[leader, L], [follower, F]]) {
      for (const w of v.wheels) w.rotation.z = -(s[0] / 1000) / w.userData.r // rolls by the distance actually travelled
      v.root.visible = shown
      v.outline.visible = g === state.group
      v.label.visible = state.labels && shown
      v.root.updateMatrixWorld()
      world[v.name] = v.antenna.getWorldPosition(world[v.name] ?? new THREE.Vector3())
    }
    const next = frameAt(state.arm, g, t + exposure) // exposing from sample − exposure time to the sample
    leader.exposure.visible = !!next && next[4] >= t
    const tick = tickAt(state.arm, g, t)
    const error = tick[8] - kin(a.paths[2 * g], tick[4])[0]
    ghosts[g].position.x = leader.root.position.x + state.mag * error / 1000
    ghosts[g].visible = state.ghost && g === state.group
    // CSS2D labels ignore their parent's visibility; the estimate is labelled only where it cannot cover L's label
    ghosts[g].userData.label.visible = state.labels && ghosts[g].visible && state.view === 'follow'
  }
}

const nodePos = (name) => world[name] ?? (world[name] = new THREE.Vector3(...NODES[name]))
function updateLinks(t, windowUs) {
  const a = M.arms[state.arm], pos = links.geometry.attributes.position, col = links.geometry.attributes.color
  const mpos = markers.geometry.attributes.position, mcol = markers.geometry.attributes.color
  let n = 0, m = 0, onAir = -1
  if (state.links) for (let i = lastAtMost(a.start, t); i >= 0 && n < links.userData.n; i--) {
    if (a.end[i] < t - windowUs) { if (a.start[i] < t - windowUs - 3000) break; continue }
    const r = a.air[i], src = nodePos(r[4]), dst = nodePos(r[5][0]), color = typeColors[a.cat[i]]
    const live = t < a.end[i], alpha = live ? 0.9 : 0.5 * (1 - (t - a.end[i]) / windowUs)
    pos.setXYZ(2 * n, src.x, src.y, src.z); pos.setXYZ(2 * n + 1, dst.x, dst.y, dst.z)
    col.setXYZW(2 * n, color.r, color.g, color.b, alpha); col.setXYZW(2 * n + 1, color.r, color.g, color.b, alpha)
    n++
    if (live && m < 8) {
      onAir = i
      tmpA.copy(src).lerp(dst, (t - a.start[i]) / (a.end[i] - a.start[i]))
      mpos.setXYZ(m, tmpA.x, tmpA.y, tmpA.z); mcol.setXYZ(m, color.r, color.g, color.b); m++
    }
  }
  links.geometry.setDrawRange(0, 2 * n); pos.needsUpdate = col.needsUpdate = true
  markers.geometry.setDrawRange(0, m); mpos.needsUpdate = mcol.needsUpdate = true
  if (onAir < 0) { const i = lastAtMost(a.start, t); if (i >= 0 && t < a.end[i]) onAir = i }
  apMat.color.copy(onAir >= 0 ? typeColors[a.cat[onAir]] : tmpC.set(P.node))
  return onAir
}

// ---------- views -------------------------------------------------------------------------------
function groupCenter(out) {
  const l = vehicles[2 * state.group].root.position, f = vehicles[2 * state.group + 1].root.position
  return out.set((l.x + f.x) / 2 - 0.4, 0, LANE_Z[state.group])
}
function setView(name) {
  state.view = name
  for (const b of $('views').children) b.setAttribute('aria-pressed', String(b.dataset.view === name))
  const flat = name === 'top' || name === 'side'
  camera = flat ? ortho : persp
  controls.object = camera
  controls.enableRotate = !flat
  controls.maxPolarAngle = flat ? Math.PI / 2 : Math.PI * 0.495
  if (name === 'iso') { persp.position.set(-5.4, 4.2, 6.6); controls.target.set(-0.3, 0.3, -0.2) }
  else if (name === 'top') { ortho.position.set(-0.6, 40, 0.001); controls.target.set(-0.6, 0, 0); ortho.zoom = 1 }
  else if (name === 'side') { // elevation of the selected pair only, tracking it along the lane
    groupCenter(followAt); ortho.position.set(followAt.x, 0.5, followAt.z + 40); controls.target.set(followAt.x, 0.5, followAt.z); ortho.zoom = 1
  }
  else { groupCenter(followAt); persp.position.set(followAt.x - 2.4, 1.5, followAt.z + 2.6); controls.target.set(followAt.x + 0.2, 0.25, followAt.z) }
  fitOrtho()
  controls.update()
  if (grid) applyLayers()
  dirty = true
}
function follow() { // translate the camera with the selected pair, keeping whatever orbit the user set
  groupCenter(tmpB)
  tmpA.subVectors(tmpB, followAt)
  if (tmpA.lengthSq() > 0) { camera.position.add(tmpA); controls.target.add(tmpA); followAt.copy(tmpB); controls.update() }
}

// ---------- viewport overlays -------------------------------------------------------------------
const triad = $('triad'), tctx = triad.getContext('2d')
function drawTriad() {
  const s = triad.width, c = s / 2
  tctx.clearRect(0, 0, s, s)
  const axes = [['x', '#d62728', [1, 0, 0]], ['y', '#2ca02c', [0, 1, 0]], ['z', '#1f77b4', [0, 0, 1]]]
    .map(([n, color, v]) => { tmpA.set(...v).transformDirection(camera.matrixWorldInverse); return [n, color, tmpA.x, tmpA.y, tmpA.z] })
    .sort((p, q) => p[4] - q[4])
  tctx.lineWidth = 3; tctx.font = '600 24px "IBM Plex Mono", monospace'; tctx.textAlign = 'center'; tctx.textBaseline = 'middle'
  for (const [n, color, x, y] of axes) {
    tctx.strokeStyle = tctx.fillStyle = color
    tctx.beginPath(); tctx.moveTo(c, c); tctx.lineTo(c + x * 56, c - y * 56); tctx.stroke()
    tctx.fillText(n, c + x * 72, c - y * 72)
  }
}
function drawScalebar() {
  const bar = $('scalebar')
  if (camera !== ortho) { bar.style.display = 'none'; return }
  const pxPerM = $('view').clientHeight / ((ortho.top - ortho.bottom) / ortho.zoom)
  const metres = [0.1, 0.2, 0.5, 1, 2, 5].find((m) => m * pxPerM >= 60) ?? 5
  bar.style.display = 'block'
  bar.firstElementChild.style.width = metres * pxPerM + 'px'
  bar.lastElementChild.textContent = metres >= 1 ? `${metres} m` : `${metres * 1000} mm`
}

let keyNote = null
function traced() { // the report's causal trace, as statements derived from the records
  const { group: g, frame: f, window_us: w } = M.meta.key, period = M.meta.period_us
  const fr = (arm) => M.arms[arm].frames[g][f]
  const d0 = fr(0)[16], d1 = fr(1)[16], before = Math.floor(fr(0)[4] / period) * period, after = Math.ceil(d0 / period) * period
  const age = (arm, t) => fmt(t - M.arms[arm].ticks[g][t / period][9], 1)
  return { w, html: `<button type="button" id="annotclose" aria-label="Hide this note">Hide</button><b>Traced event, STUDY-001 report §7</b><p>G${g + 1} frame ${f}, sampled at ${fmt(fr(0)[4])} ms, reached F${g + 1} at ${fmt(d0)} ms in the silent run and at ${fmt(d1)} ms with quantized feedback: ${fmt(d1 - d0)} ms later.</p><p>Sample age at F${g + 1}, tick ${before / period} (${fmt(before)} ms): ${age(0, before)} ms silent, ${age(1, before)} ms quantized. Tick ${after / period} (${fmt(after)} ms): ${age(0, after)} ms silent, ${age(1, after)} ms quantized.</p>` }
}

// ---------- panels ------------------------------------------------------------------------------
const cam = $('camview'), cctx = cam.getContext('2d'), camImage = cctx.createImageData(320, 240)
let camKey = '', logKey = ''

function profileLevels(position, gain, contrast, blurPx) { // vision.profile, column by column
  const period = 32, px = 0.5, left = position - 320 * px / 2, widen = blurPx * px / 2
  const darkBefore = (u) => { const whole = Math.floor(u / period), rest = u - whole * period; return whole * period / 2 + Math.min(rest, period / 2) }
  const light = gain, dark = gain * (1 - contrast), out = new Float32Array(320)
  for (let c = 0; c < 320; c++) {
    const a = left + c * px - widen, b = left + (c + 1) * px + widen
    out[c] = light - (light - dark) * (darkBefore(b) - darkBefore(a)) / (b - a)
  }
  return out
}

function updateCamera(t) {
  const g = state.group, fr = frameAt(state.arm, g, t)
  $('camtitle').textContent = `Leader camera, L${g + 1}, ${ARMS[state.arm].toLowerCase()} run`
  if (!fr) return
  const key = `${state.arm}/${g}/${fr[3]}`
  if (key !== camKey) {
    camKey = key
    const [light, blur, noise] = fr[6].split('-')
    const speed = kin(M.arms[state.arm].paths[2 * g], fr[4])[1]
    const levels = profileLevels(fr[5], M.meta.light_gain[light], M.meta.contrast, M.meta.defocus_px + Math.abs(speed) * M.meta.exposure_s / 0.5)
    const r = rng(fr[3] * 7919 + g * 104729), sigma = M.meta.noise_level[noise], d = camImage.data
    for (let y = 0; y < 240; y++) for (let x = 0; x < 320; x++) {
      const v = clamp(Math.round(levels[x] + (r() + r() + r() + r() + r() + r() - 3) * 1.41 * sigma), 0, 255), o = (y * 320 + x) * 4
      d[o] = d[o + 1] = d[o + 2] = v; d[o + 3] = 255
    }
    cctx.putImageData(camImage, 0, 0)
    cctx.fillStyle = TYPES[0].color; cctx.fillRect(159.5, 0, 1, 240)
    cctx.fillStyle = '#ffffff'; cctx.fillRect(12, 222, 20, 2); cctx.font = '12px "IBM Plex Mono", monospace'; cctx.fillText('10 mm', 36, 227)
    const action = fr[7], service = action === 'fast' ? fr[8] : action === 'precise' ? fr[9] : fr[10]
    $('cframe').textContent = `${fr[3]} at ${fmt(fr[4])} ms`
    $('cbin').textContent = fr[6]
    $('cpath').textContent = `${action}, ${service} µs`
    const err = (v, d) => v == null ? 'failed' : signed(v, d)
    $('cerr').textContent = `${err(fr[12], 4)} / ${err(fr[11], 3)} mm`
  }
}

function updateGroupState(t) { // both runs of the selected pair at t, from the recorded segments and the last tick
  const g = state.group, tol = M.meta.tolerances, cells = [[], [], [], [], [], []]
  for (let arm = 0; arm < 2; arm++) {
    const a = M.arms[arm], L = kin(a.paths[2 * g], t), F = kin(a.paths[2 * g + 1], t), tick = tickAt(arm, g, t)
    cells[0].push(signed(L[0] - F[0] - M.meta.gap_mm, 3))
    cells[1].push(signed(L[1] - F[1], 2))
    cells[2].push(signed(tick[7], 1))
    cells[3].push(tick[9] == null ? '–' : fmt(tick[4] - tick[9], 1))
    cells[4].push(signed(tick[8] - kin(a.paths[2 * g], tick[4])[0], 3))
    cells[5].push(tick[3] < M.meta.warmup_ticks ? 'warm-up' : ((tick[5] / tol.position_mm) ** 2 + (tick[6] / tol.speed_mm_s) ** 2 + (tick[7] / tol.control_mm_s2) ** 2).toFixed(3))
  }
  const names = [['e_p [mm]', 'Gap error at t'], ['e_v [mm/s]', 'Speed error at t'], ['u* [mm/s²]', 'Follower control input'],
    ['Sample age* [ms]', 'Age of the newest fused sample'], ['Est. error* [mm]', "Follower's estimate of the leader minus truth"], ['Stage cost*', 'Normalized stage cost of the pair']]
  $('gstate').innerHTML = names.map(([n, tip], i) => `<tr title="${tip}"><td>${n}</td><td class="num">${cells[i][0]}</td><td class="num">${cells[i][1]}</td></tr>`).join('')
  $('statetitle').textContent = `Pair G${g + 1} at t (* at the last control tick)`
}

function updateFifo(t, onAir) {
  const c = $('fifo'), dpr = Math.min(devicePixelRatio, 2), W = c.clientWidth, H = c.clientHeight
  if (c.width !== Math.round(W * dpr)) { c.width = Math.round(W * dpr); c.height = Math.round(H * dpr) }
  const x = c.getContext('2d'); x.setTransform(dpr, 0, 0, dpr, 0, 0); x.clearRect(0, 0, W, H)
  const a = M.arms[state.arm], range = Math.ceil(M.maxQueue / 10000) * 10000, L = 8, R = W - 8, sx = (us) => L + us / range * (R - L)
  const first = lastAtMost(a.start, t), last = lastAtMost(a.reg, t)
  const counts = [0, 0, 0, 0]
  for (let i = Math.max(first, 0); i <= last; i++) {
    if (a.end[i] <= t) continue
    const x0 = sx(Math.max(0, a.start[i] - t)), x1 = sx(a.end[i] - t)
    x.fillStyle = TYPES[a.cat[i]].color; x.fillRect(x0, 8, Math.max(1, x1 - x0 - 1), 24)
    if (a.start[i] > t) counts[a.cat[i]]++
  }
  x.strokeStyle = P.line; x.strokeRect(L + 0.5, 7.5, R - L - 1, 25)
  x.fillStyle = P.ink2; x.font = '12px "IBM Plex Mono", monospace'; x.textAlign = 'center'; x.textBaseline = 'top'
  for (let ms = 0; ms * 1000 <= range; ms += 10) { const px = Math.round(sx(ms * 1000)) + 0.5; x.fillRect(px - 0.5, 33, 1, 4); x.fillText(String(ms), px, 39) }
  x.textAlign = 'right'; x.fillText('time to service [ms]', R, 58)
  const queued = counts.reduce((p, q) => p + q, 0)
  const live = onAir >= 0 ? `On air ${nodeName(a.air[onAir][4])} → ${nodeName(a.air[onAir][5][0])}, ${fmt(a.end[onAir] - t)} ms left` : 'Channel idle'
  $('fifotext').textContent = `${live}\nQueued ${queued} frames, backlog ${fmt(backlog(a, t), 2)} ms`
}

function updateLog(t) {
  const times = M.arms[state.arm].eventTimes[state.group], list = M.arms[state.arm].events[state.group]
  const now = lastAtMost(times, t), key = `${state.arm}/${state.group}/${now}`
  if (key === logKey) return
  logKey = key
  const from = Math.max(0, now - 60), to = Math.min(list.length, now + 25)
  let html = ''
  for (let i = from; i < to; i++) {
    const [at, who, what] = list[i]
    html += `<tr class="${i === now ? 'now' : i > now ? 'next' : ''}"><td>${fmt(at)}</td><td>${esc(who)}</td><td>${esc(what)}</td></tr>`
  }
  const body = $('log').tBodies[0]; body.innerHTML = html
  $('logtitle').textContent = `Event log, G${state.group + 1}, ${ARMS[state.arm].toLowerCase()} run`
  const row = body.querySelector('tr.now'), box = $('logbox')
  if (row) box.scrollTop = row.offsetTop - box.clientHeight / 2
}

function updateTracks(t) {
  const c = $('tracks'), dpr = Math.min(devicePixelRatio, 2), W = c.clientWidth, H = c.clientHeight
  if (c.width !== Math.round(W * dpr) || c.height !== Math.round(H * dpr)) { c.width = Math.round(W * dpr); c.height = Math.round(H * dpr) }
  const x = c.getContext('2d'); x.setTransform(dpr, 0, 0, dpr, 0, 0); x.clearRect(0, 0, W, H)
  const span = state.span, t0 = span >= END ? 0 : t - 0.75 * span, t1 = t0 + span
  const L = 196, R = W - 14, sx = (u) => L + (u - t0) / span * (R - L)
  const g = state.group, period = M.meta.period_us
  const rows = [
    { name: 'Channel, silent', h: 15, kind: 'gantt', arm: 0 },
    { name: 'Channel, quantized', h: 15, kind: 'gantt', arm: 1 },
    { name: `Gap error e_p, G${g + 1} [mm]`, h: 36, kind: 'ep', range: [-8, 8], ticks: [-5, 0, 5] },
    { name: `Sample age, F${g + 1} [ms]`, h: 36, kind: 'age', range: [0, Math.ceil(M.maxAge / 10000) * 10], ticks: [0, 40, 80] },
    { name: 'Channel backlog [ms]', h: 36, kind: 'backlog', range: [0, Math.ceil(M.maxQueue / 10000) * 10], ticks: [0, 20, 40] },
  ]
  let y = 8
  for (const row of rows) { row.y = y; y += row.h + (row.kind === 'gantt' ? 4 : 10) }
  const bottom = y - 6
  x.font = '13px "IBM Plex Sans", sans-serif'; x.textBaseline = 'middle'
  // shared background: warm-up, the traced event, control ticks
  const shade = (a, b, color) => { const x0 = Math.max(L, sx(a)), x1 = Math.min(R, sx(b)); if (x1 > x0) { x.fillStyle = color; x.fillRect(x0, 4, x1 - x0, bottom - 4) } }
  shade(0, M.meta.warmup_ticks * period, P.warm)
  shade(M.meta.key.window_us[0], M.meta.key.window_us[1], P.event)
  if (span <= 200e3) { x.fillStyle = P.grid; for (let k = Math.ceil(t0 / period); k * period <= t1; k++) x.fillRect(Math.round(sx(k * period)), 4, 1, bottom - 4) }
  for (const row of rows) {
    x.fillStyle = P.ink; x.textAlign = 'left'
    x.fillText(row.name, 10, row.y + (row.kind === 'gantt' ? row.h / 2 : 9))
    if (row.kind === 'gantt') {
      const a = M.arms[row.arm]
      x.globalAlpha = row.arm === state.arm ? 1 : 0.55
      for (let i = Math.max(0, lastAtMost(a.start, t0) - 1); i < a.start.length && a.start[i] < t1; i++) {
        if (a.end[i] < t0) continue
        const x0 = Math.max(L, sx(a.start[i])), x1 = Math.min(R, sx(a.end[i]))
        if (x1 <= x0) continue
        x.fillStyle = TYPES[a.cat[i]].color; x.fillRect(x0, row.y, Math.max(1, x1 - x0 - 0.5), row.h)
      }
      x.globalAlpha = 1
      x.strokeStyle = P.line; x.strokeRect(L + 0.5, row.y - 0.5, R - L - 1, row.h + 1)
      continue
    }
    const [lo, hi] = row.range, sy = (v) => row.y + row.h - (clamp(v, lo, hi) - lo) / (hi - lo) * row.h
    x.strokeStyle = P.line; x.lineWidth = 1; x.strokeRect(L + 0.5, row.y - 0.5, R - L - 1, row.h + 1)
    x.fillStyle = P.ink2; x.textAlign = 'right'; x.font = '12px "IBM Plex Mono", monospace'
    for (const v of row.ticks) { const py = Math.round(sy(v)) + 0.5; x.fillText(String(v), L - 6, py); x.fillStyle = P.grid; x.fillRect(L, py, R - L, 1); x.fillStyle = P.ink2 }
    x.font = '13px "IBM Plex Sans", sans-serif'
    for (const arm of [0, 1]) {
      const a = M.arms[arm]
      x.strokeStyle = P.ink; x.lineWidth = 1.4; x.setLineDash(arm ? [5, 3] : []); x.beginPath()
      if (row.kind === 'age') { // a value per control tick, held until the next one
        let first = true
        for (let k = Math.max(0, Math.floor(t0 / period)); k * period <= t1 && k < M.meta.ticks; k++) {
          const r = a.ticks[g][k]; if (r[9] == null) continue
          const xa = Math.max(L, sx(k * period)), xb = Math.min(R, sx((k + 1) * period)), py = sy((r[4] - r[9]) / 1000)
          if (first) { x.moveTo(xa, py); first = false } else x.lineTo(xa, py)
          x.lineTo(xb, py)
        }
      } else {
        const n = Math.max(2, Math.round(R - L))
        for (let i = 0; i <= n; i++) {
          const u = t0 + span * i / n
          if (u < 0 || u >= END) continue
          const v = row.kind === 'ep' ? kin(a.paths[2 * g], u)[0] - kin(a.paths[2 * g + 1], u)[0] - M.meta.gap_mm : backlog(a, u) / 1000
          i ? x.lineTo(L + i, sy(v)) : x.moveTo(L, sy(v))
        }
      }
      x.stroke()
    }
    x.setLineDash([])
  }
  // time axis and cursor
  const raw = span / 8 / 1000, mag = 10 ** Math.floor(Math.log10(raw)), step = [1, 2, 5, 10].map((m) => m * mag).find((s) => s >= raw) * 1000
  x.fillStyle = P.ink2; x.font = '12px "IBM Plex Mono", monospace'; x.textAlign = 'center'; x.textBaseline = 'top'
  for (let u = Math.ceil(t0 / step) * step; u <= t1; u += step) { const px = Math.round(sx(u)) + 0.5; x.fillRect(px, bottom - 2, 1, 5); x.fillText(span >= 1e6 ? `${u / 1e6} s` : `${fmt(u, step < 1000 ? 1 : 0)}`, px, bottom + 5) }
  x.textAlign = 'left'; x.fillText(span >= 1e6 ? 'time' : 'time [ms]', 10, bottom + 5)
  x.fillStyle = P.ink; x.fillRect(Math.round(sx(t)) - 0.5, 4, 1.5, bottom - 2)
}

function updatePanels(t, onAir) {
  const period = M.meta.period_us
  $('hud').textContent = [`t      ${fmt(t)} ms   tick ${Math.floor(t / period)}`, `run    ${ARMS[state.arm]}`,
    `view   ${{ iso: 'Iso, perspective', top: 'Top, orthographic', side: 'Side, orthographic', follow: `Follow G${state.group + 1}, perspective` }[state.view]}`,
    `scale  gap error ×${state.mag} (display only)`].join('\n')
  const near = t >= keyNote.w[0] - 5000 && t <= keyNote.w[1] + 10000
  $('annot').classList.toggle('on', near && !keyNote.hidden)
  for (const arm of [0, 1]) { const j = runningJ(arm, t); $('j' + arm).textContent = j == null ? 'warm-up' : j.toFixed(4) }
  const j0 = runningJ(0, t), j1 = runningJ(1, t)
  $('jd').textContent = j0 == null ? '–' : signed(j1 - j0, 4)
  $('clock').textContent = `t = ${fmt(t)} ms · tick ${Math.floor(t / period)}`
  $('ov-head').style.left = t / END * 100 + '%'
  if (!scrubbing) $('seek').value = String(Math.round(t))
  updateGroupState(t)
  updateCamera(t)
  updateFifo(t, onAir)
  updateLog(t)
  updateTracks(t)
  drawScalebar()
}

// ---------- controls ----------------------------------------------------------------------------
let scrubbing = false
function bindUI() {
  const meta = M.meta
  $('types').innerHTML = TYPES.map((type, i) => {
    const [lo, hi] = M.airtime[i]
    const span = lo === hi ? `${lo} µs` : hi >= 1000 ? `${(lo / 1000).toFixed(2)}–${(hi / 1000).toFixed(2)} ms` : `${lo}–${hi} µs`
    return `<i style="background:${type.color}"></i><span>${type.name}</span><span class="num">${span}</span>`
  }).join('')
  $('zonekey').innerHTML = LIGHTS.map((name) => `<span data-zone="${name}">${name}</span>`).join('')
  const paintKey = () => { for (const s of $('zonekey').children) { s.style.background = P.zones[s.dataset.zone]; s.style.color = P.ink } }
  paintKey()
  new MutationObserver(paintKey).observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] })
  matchMedia('(prefers-color-scheme: dark)').addEventListener('change', paintKey)
  $('J0').textContent = M.arms[0].run.cost.toFixed(4); $('J1').textContent = M.arms[1].run.cost.toFixed(4)
  $('Jd').textContent = signed(M.arms[1].run.cost - M.arms[0].run.cost, 4)
  $('source').textContent = `Data data/bursty-e0.json · ${M.count.toLocaleString('en-US')} records · package ${meta.source_sha256.slice(0, 12)} · protocol ${meta.protocol_sha256.slice(0, 12)}`
  $('check').textContent = meta.anchor ? `Export verified against ${meta.anchor}` : 'No committed extract to verify against'
  keyNote = traced(); $('annot').innerHTML = keyNote.html
  $('annotclose').onclick = () => { keyNote.hidden = true; dirty = true }
  $('ov-warm').style.width = meta.warmup_ticks * meta.period_us / END * 100 + '%'
  $('ov-key').style.left = meta.key.window_us[0] / END * 100 + '%'
  const options = (id, list, value) => { $(id).innerHTML = list.map(([v, text]) => `<option value="${v}">${text}</option>`).join(''); $(id).value = String(value) }
  options('speed', SPEEDS, state.speed); options('span', SPANS, state.span); options('mag', SCALES.map((s) => [s, `×${s}`]), state.mag)
  $('speed').onchange = (e) => { state.speed = +e.target.value }
  $('span').onchange = (e) => { state.span = +e.target.value; dirty = true }
  $('mag').onchange = (e) => { state.mag = +e.target.value; dirty = true }
  for (const id of ['links', 'ghost', 'zones', 'labels', 'grid']) {
    $(id).checked = state[id]
    $(id).onchange = (e) => { state[id] = e.target.checked; applyLayers(); dirty = true }
  }
  applyLayers()
  const setArm = (arm) => { state.arm = arm; $('arm0').setAttribute('aria-pressed', String(arm === 0)); $('arm1').setAttribute('aria-pressed', String(arm === 1)); camKey = ''; dirty = true }
  const setGroup = (g) => { state.group = g; for (const b of $('groups').children) b.setAttribute('aria-pressed', String(+b.dataset.group === g)); camKey = ''; if (state.view === 'follow' || state.view === 'side') setView(state.view); dirty = true }
  $('arm0').onclick = () => setArm(0); $('arm1').onclick = () => setArm(1)
  for (const b of $('views').children) b.onclick = () => setView(b.dataset.view)
  for (const b of $('groups').children) b.onclick = () => setGroup(+b.dataset.group)
  const seek = (t) => { state.t = clamp(t, 0, END - 1); dirty = true }
  $('play').onclick = () => play(!state.playing)
  $('back').onclick = () => { play(false); seek((Math.ceil(state.t / meta.period_us) - 1) * meta.period_us) }
  $('fwd').onclick = () => { play(false); seek((Math.floor(state.t / meta.period_us) + 1) * meta.period_us) }
  $('seek').oninput = (e) => seek(+e.target.value)
  $('copylink').onclick = async () => {
    const button = $('copylink')
    try { await navigator.clipboard.writeText(link()); button.textContent = 'Copied' } catch { button.textContent = 'Copy failed' }
    setTimeout(() => { button.textContent = 'Copy link' }, 1600)
  }
  $('seek').onpointerdown = () => { scrubbing = true }
  addEventListener('pointerup', () => { scrubbing = false })
  $('traced').onclick = () => {
    keyNote.hidden = false
    seek(meta.key.window_us[0] - 2000); setGroup(meta.key.group); setArm(1)
    state.speed = 0.001; $('speed').value = '0.001'; state.span = 20e3; $('span').value = '20000'; play(true)
  }
  addEventListener('keydown', (e) => {
    if (e.target.closest?.('select, input') || (e.key === ' ' && e.target.closest?.('button'))) return
    if (e.key === ' ') { e.preventDefault(); play(!state.playing) }
    else if (e.key === 'ArrowRight') { e.preventDefault(); $('fwd').click() }
    else if (e.key === 'ArrowLeft') { e.preventDefault(); $('back').click() }
    else if (e.key === 'e' || e.key === 'E') $('traced').click()
  })
  setArm(state.arm); setGroup(state.group); play(state.playing)
}
function play(on) {
  state.playing = on
  $('playicon').setAttribute('d', on ? 'M3 2h4v12H3zM9 2h4v12H9z' : 'M4 2v12l10-6z')
  $('play').setAttribute('aria-label', on ? 'Pause' : 'Play')
}
function applyLayers() {
  grid.visible = ruler.visible = state.grid && state.view !== 'side' // in elevation the floor grid collapses onto a line
  for (const label of ruler.children) if (label.isCSS2DObject) label.visible = ruler.visible
  for (const zone of lanes.zones) zone.visible = state.zones
}

// ---------- loop --------------------------------------------------------------------------------
let dirty = true, prevNow = performance.now(), failures = 0, lastT = -1
function frame(now) {
  requestAnimationFrame(frame)
  try { step(now) } catch (error) { if (failures++ < 3) console.error(error) }
}
function step(now) {
  const dt = Math.min(0.1, (now - prevNow) / 1000); prevNow = now
  const dtSim = state.playing ? dt * state.speed : 0
  if (state.playing) { state.t += dtSim * 1e6; if (state.t >= END - 1) { state.t = END - 1; play(false) } }
  const t = state.t
  if (t === lastT && !dirty && !state.playing) return
  updateVehicles(t)
  const onAir = updateLinks(t, clamp(dtSim * 4e6, 150, 15000))
  if (state.view === 'follow' || state.view === 'side') follow()
  renderer.render(scene, camera)
  labels.render(scene, camera)
  drawTriad()
  updatePanels(t, onAir)
  lastT = t; dirty = false
}
}

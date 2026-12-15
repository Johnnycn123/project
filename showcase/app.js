// 3D replay of one recorded STUDY-001 episode. Everything that moves for a reason comes from
// data/bursty-e0.json, which showcase/export_episode.py writes from the simulator: vehicle segments,
// control ticks, sensing frames and every frame on the shared channel. The scene adds only looks:
// suspension, cargo sway and wheels are springs driven by the recorded accelerations.
{
'use strict'
const $ = (id) => document.getElementById(id)
const loadText = $('loadtext'), loadBar = document.querySelector('#loadbar i')
if (!window.THREE) {
  loadText.textContent = '：三维引擎没能从 cdn.jsdelivr.net 加载，请检查网络后刷新。'
  throw new Error('three.js did not load')
}
THREE.ColorManagement.legacyMode = false

// ---------- constants ---------------------------------------------------------------------------
const KIND = ['#257de0', '#f47230', '#00b894', '#f2a600'] // sensing data, background data, feedback, request/grant/ack
const KIND_NAME = ['感知数据', '背景数据', '反馈广播', '请求 · 许可 · 确认']
const ARM_NAME = ['静默', '量化反馈']
const LANE_Z = [-1.7, 0, 1.7]
const MM0 = 2300 // track position shown at x = 0
const X0 = -6.4, X1 = 5.0 // where the striped lanes run
const AP_POS = [0.4, 3.35, 0]
const RAIL0 = AP_POS[0] - 0.4, RAIL_Y = AP_POS[1] + 0.12 // the queue train's head and height
const MAGS = [1, 10, 50, 100]
const SPAN = { 1: 400e3, 0.1: 120e3, 0.01: 40e3, 0.001: 12e3 } // channel strip window per speed, in µs
const LIGHT = { dark: '黑暗', dim: '昏暗', normal: '正常', bright: '明亮' }
const BLUR = { sharp: '清晰', blurred: '模糊' }
const NOISE = { clean: '低噪', noisy: '高噪' }
const PATH = { fast: '快路径', precise: '精路径', refine: '渐进精化', progressive: '渐进精化' }
const small = Math.min(innerWidth, innerHeight) < 700
const reduce = matchMedia('(prefers-reduced-motion: reduce)').matches
const state = { t: 0, arm: 0, speed: 0.01, playing: !reduce, shot: reduce ? 'overview' : 'auto', mag: 50, group: 0 }

const fmtMs = (us) => (us / 1000).toFixed(3) + ' ms'
const fmtSigned = (v, d) => (v >= 0 ? '+' : '−') + Math.abs(v).toFixed(d)
const clamp = (v, a, b) => Math.min(b, Math.max(a, v))
const v3 = (x, y, z) => new THREE.Vector3(x, y, z)
function rng(seed) { // mulberry32, for scenery and camera noise only
  return () => { seed |= 0; seed = seed + 0x6d2b79f5 | 0; let t = Math.imul(seed ^ seed >>> 15, 1 | seed); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296 }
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
    loadText.textContent = `：已接收 ${(got / 1048576).toFixed(1)} MB`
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
  const tol = meta.tolerances
  let maxQueue = 0
  for (const a of arms) {
    a.air.sort((p, q) => p[7] - q[7] || p[6] - q[6])
    a.start = Float64Array.from(a.air, (r) => r[7])
    a.reg = Float64Array.from(a.air, (r) => r[6])
    a.end = Float64Array.from(a.air, (r) => r[8])
    a.cat = Uint8Array.from(a.air, (r) => r[3] === 'feedback' ? 2 : r[3] === 'data' ? (r[4].startsWith('leader') ? 0 : 1) : 3)
    for (let i = 0; i < a.air.length; i++) { // work still ahead just before each frame starts, the one on air included
      const j = lastAtMost(a.reg, a.start[i] - 1)
      if (j >= i) maxQueue = Math.max(maxQueue, a.end[j] - a.start[i] + 1)
    }
    // running J: stage costs of every group after warm-up, as fleet.run_episode adds them
    a.cum = new Float64Array(meta.ticks + 1)
    for (let k = 0; k < meta.ticks; k++) {
      let c = 0
      if (k >= meta.warmup_ticks) for (let g = 0; g < meta.groups; g++) {
        const r = a.ticks[g][k]
        c += (r[5] / tol.position_mm) ** 2 + (r[6] / tol.speed_mm_s) ** 2 + (r[7] / tol.control_mm_s2) ** 2
      }
      a.cum[k + 1] = a.cum[k] + c
    }
  }
  return { meta, arms, zones, maxQueue }
}

function lastAtMost(sorted, value) { // index of the last element <= value, or -1
  let lo = 0, hi = sorted.length - 1, found = -1
  while (lo <= hi) { const mid = (lo + hi) >> 1; if (sorted[mid] <= value) { found = mid; lo = mid + 1 } else hi = mid - 1 }
  return found
}

function kin(segments, t) { // position mm, speed mm/s, acceleration mm/s² of a recorded vehicle at t µs
  let lo = 0, hi = segments.length - 1
  while (lo < hi) { const mid = (lo + hi + 1) >> 1; if (segments[mid][0] <= t) lo = mid; else hi = mid - 1 }
  const s = segments[lo], dt = (t - s[0]) / 1e6
  return [s[1] + s[2] * dt + 0.5 * s[3] * dt * dt, s[2] + s[3] * dt, s[3]]
}

// ---------- boot --------------------------------------------------------------------------------
let M // model
const start = (saved) => {
  for (const key of Object.keys(state)) if (saved && typeof saved[key] === typeof state[key]) state[key] = saved[key]
  init().catch((error) => { loadText.textContent = '：载入失败，' + error.message; console.error(error) })
}
window.claude?.hot?.snapshot?.(() => ({ ...state }))
window.claude?.hot?.ready ? window.claude.hot.ready(start) : start(window.claude?.hot?.data ?? {})

async function init() {
  loadText.textContent = '：读取回合记录'
  M = buildModel(await fetchRecords('data/bursty-e0.json'))
  loadText.textContent = '：搭建场景'
  await new Promise((resolve) => setTimeout(resolve, 0))
  buildScene()
  bindUI()
  $('loading').remove()
  if (new URLSearchParams(location.search).has('debug')) window.showcase = { state, step: (ms = 16) => { prev -= ms; step(performance.now()) } }
  requestAnimationFrame(frame)
}

// ---------- scene -------------------------------------------------------------------------------
let renderer, labels, scene, camera, controls, hemi, sun, env
const look = {} // materials and objects the theme changes
const vehicles = [], ghosts = [], antennas = {}
let ap, apRing, queueMesh, heads, trail, bursts, pulses, qScale, railEnd

function canvasTexture(w, h, paint, srgb = true) {
  const c = document.createElement('canvas'); c.width = w; c.height = h
  paint(c.getContext('2d'), w, h)
  const t = new THREE.CanvasTexture(c)
  if (srgb) t.encoding = THREE.sRGBEncoding
  t.anisotropy = renderer.capabilities.getMaxAnisotropy()
  return t
}
const std = (color, o = {}) => new THREE.MeshStandardMaterial({ color, roughness: 0.6, metalness: 0, ...o })
const rbox = (w, h, d, r) => THREE.RoundedBoxGeometry ? new THREE.RoundedBoxGeometry(w, h, d, 3, r) : new THREE.BoxGeometry(w, h, d)
function mesh(geometry, material, x, y, z, parent, shadow = true) {
  const m = new THREE.Mesh(geometry, material)
  m.position.set(x, y, z); m.castShadow = shadow; m.receiveShadow = true
  parent.add(m); return m
}
function tag(text, cls = '') {
  const div = document.createElement('div'); div.className = 'tag ' + cls; div.textContent = text
  return new THREE.CSS2DObject(div)
}

function buildScene() {
  renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' })
  renderer.setPixelRatio(Math.min(devicePixelRatio, small ? 1.25 : 2))
  renderer.setSize(innerWidth, innerHeight)
  renderer.outputEncoding = THREE.sRGBEncoding
  renderer.toneMapping = THREE.ACESFilmicToneMapping
  renderer.shadowMap.enabled = true
  renderer.shadowMap.type = THREE.PCFSoftShadowMap
  $('stage').append(renderer.domElement)
  labels = new THREE.CSS2DRenderer()
  labels.setSize(innerWidth, innerHeight)
  Object.assign(labels.domElement.style, { position: 'absolute', inset: '0', pointerEvents: 'none' })
  $('stage').append(labels.domElement)

  scene = new THREE.Scene()
  camera = new THREE.PerspectiveCamera(small ? 50 : 40, innerWidth / innerHeight, 0.05, 220)
  camera.position.set(-9.5, 7.2, 10.5)
  controls = new THREE.OrbitControls(camera, renderer.domElement)
  controls.target.set(0.2, 0.8, 0)
  controls.enableDamping = true
  controls.maxPolarAngle = Math.PI * 0.49
  controls.minDistance = 0.8; controls.maxDistance = 40
  controls.addEventListener('start', () => setShot('free'))

  env = environmentMap()
  scene.environment = env
  hemi = new THREE.HemisphereLight(0xffffff, 0xffffff, 1)
  sun = new THREE.DirectionalLight(0xffffff, 1)
  sun.position.set(-7, 12, 6)
  sun.castShadow = true
  sun.shadow.mapSize.set(small ? 1024 : 2048, small ? 1024 : 2048)
  Object.assign(sun.shadow.camera, { left: -11, right: 11, top: 9, bottom: -9, near: 1, far: 40 })
  sun.shadow.bias = -0.0004; sun.shadow.normalBias = 0.02
  scene.add(hemi, sun)

  buildHall()
  buildAisles()
  buildRacks()
  buildStations()
  buildAssembly()
  for (let g = 0; g < M.meta.groups; g++) {
    vehicles.push(makeAGV(g, true), makeAGV(g, false))
    ghosts.push(makeGhost())
  }
  buildRadio()
  applyLook()
  scene.updateMatrixWorld()
  const dock = $('dock')
  const dockObserver = new ResizeObserver(() => { document.documentElement.style.setProperty('--dock', dock.offsetHeight + 'px'); frameFreeArea() })
  dockObserver.observe(dock)
  const media = matchMedia('(prefers-color-scheme: dark)')
  media.addEventListener('change', applyLook)
  new MutationObserver(applyLook).observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] })
  addEventListener('resize', () => {
    renderer.setSize(innerWidth, innerHeight); labels.setSize(innerWidth, innerHeight)
    camera.aspect = innerWidth / innerHeight; frameFreeArea()
  })
}

function frameFreeArea() { // centre the view on the part of the screen the panels leave open
  const W = innerWidth, H = innerHeight
  const cam = $('cam').getBoundingClientRect(), dock = $('dock').getBoundingClientRect()
  const right = cam.width && cam.top < H / 2 ? cam.left - 8 : W
  const bottom = dock.top - 8
  camera.setViewOffset(W, H, clamp(W / 2 - right / 2, 0, W * 0.2), clamp(H / 2 - bottom / 2, 0, H * 0.2), W, H)
  camera.updateProjectionMatrix()
}

function environmentMap() { // a soft room with bright skylights, for reflections only
  const room = new THREE.Scene()
  room.add(new THREE.Mesh(new THREE.BoxGeometry(40, 16, 40), new THREE.MeshBasicMaterial({ color: 0x6f747a, side: THREE.BackSide })))
  const panel = (w, h, x, y, z, rx, ry, k) => {
    const m = new THREE.Mesh(new THREE.PlaneGeometry(w, h), new THREE.MeshBasicMaterial({ color: new THREE.Color(1, 0.97, 0.92).multiplyScalar(k), side: THREE.DoubleSide }))
    m.position.set(x, y, z); m.rotation.set(rx, ry, 0); room.add(m)
  }
  for (const x of [-12, -4, 4, 12]) panel(3, 30, x, 7.8, 0, Math.PI / 2, 0, 5)
  panel(30, 5, 0, 3, -19.5, 0, 0, 2.2)
  panel(6, 4, 19.5, 4, 0, 0, -Math.PI / 2, 1.6)
  const pm = new THREE.PMREMGenerator(renderer)
  const texture = pm.fromScene(room, 0.04).texture
  pm.dispose()
  return texture
}

function buildHall() {
  const concrete = canvasTexture(1024, 1024, (x, w, h) => {
    x.fillStyle = '#ffffff'; x.fillRect(0, 0, w, h)
    const r = rng(7)
    for (let i = 0; i < 26000; i++) { const g = 200 + r() * 55 | 0; x.fillStyle = `rgba(${g},${g},${g},${0.25 + r() * 0.35})`; x.fillRect(r() * w, r() * h, 1 + r() * 2.2, 1 + r() * 2.2) }
    for (let i = 0; i < 40; i++) { const g = 215 + r() * 40 | 0; x.fillStyle = `rgba(${g},${g - 4},${g - 8},0.18)`; x.beginPath(); x.ellipse(r() * w, r() * h, 40 + r() * 160, 30 + r() * 120, r() * 3, 0, 7); x.fill() }
    x.strokeStyle = 'rgba(120,120,120,0.35)'; x.lineWidth = 2 // saw-cut joints every 4 m of floor
    for (const p of [0, w / 2]) { x.beginPath(); x.moveTo(p, 0); x.lineTo(p, h); x.moveTo(0, p); x.lineTo(w, p); x.stroke() }
  })
  concrete.wrapS = concrete.wrapT = THREE.RepeatWrapping
  concrete.repeat.set(5, 3.5)
  look.floor = std(0xcfc9bd, { map: concrete, roughness: 0.42, envMapIntensity: 0.55 })
  const floor = mesh(new THREE.PlaneGeometry(40, 28), look.floor, 0.5, 0, 0, scene, false)
  floor.rotation.x = -Math.PI / 2
  // slab edge, so the hall reads as a cut-away model
  look.slab = std(0x8f8a82, { roughness: 0.9 })
  mesh(new THREE.BoxGeometry(40, 0.6, 28), look.slab, 0.5, -0.301, 0, scene, false)

  look.wall = std(0xe8e4dc, { roughness: 0.85 })
  const steel = std(0x5d646c, { roughness: 0.45, metalness: 0.6 })
  mesh(new THREE.BoxGeometry(16.4, 6.6, 0.2), look.wall, -0.6, 3.3, -5.0, scene)
  mesh(new THREE.BoxGeometry(0.2, 6.6, 9.9), look.wall, 7.6, 3.3, -0.15, scene)
  look.glass = new THREE.MeshStandardMaterial({ color: 0xd9e6f2, emissive: 0xffffff, emissiveIntensity: 0.6, roughness: 0.15 })
  for (let i = 0; i < 5; i++) mesh(new THREE.BoxGeometry(2.2, 1.2, 0.05), look.glass, -6.9 + i * 2.75 + 1.37, 4.9, -4.87, scene, false)
  for (let i = 0; i < 6; i++) mesh(new THREE.BoxGeometry(0.22, 6.6, 0.22), steel, -6.9 + i * 2.75, 3.3, -4.8, scene)
  for (let i = 0; i < 6; i++) { // roof trusses spanning the hall
    const x = -6.9 + i * 2.75
    mesh(new THREE.BoxGeometry(0.12, 0.18, 9.6), steel, x, 6.45, -0.2, scene, false)
    mesh(new THREE.BoxGeometry(0.05, 0.05, 9.6), steel, x, 6.05, -0.2, scene, false)
  }
  mesh(new THREE.BoxGeometry(14.6, 0.1, 0.1), steel, 0, 6.35, 0, scene, false)
}

function buildAisles() {
  const stripes = canvasTexture(64, 4, (x) => { x.fillStyle = '#ecebe6'; x.fillRect(0, 0, 64, 4); x.fillStyle = '#25272a'; x.fillRect(0, 0, 32, 4) })
  const length = X1 - X0, mid = (X0 + X1) / 2
  stripes.wrapS = THREE.RepeatWrapping
  stripes.repeat.set(length / 0.032, 1) // 32 mm period: what the leader's camera reads
  const stripeMat = std(0xffffff, { map: stripes, roughness: 0.55 })
  const paint = std(0xf4f3ef, { roughness: 0.5 })
  look.zoneMats = []
  for (let g = 0; g < M.meta.groups; g++) {
    const z = LANE_Z[g]
    const band = mesh(new THREE.PlaneGeometry(length, 0.24), stripeMat, mid, 0.002, z, scene, false)
    band.rotation.x = -Math.PI / 2
    for (const side of [-0.6, 0.6]) { const line = mesh(new THREE.PlaneGeometry(length, 0.05), paint, mid, 0.002, z + side, scene, false); line.rotation.x = -Math.PI / 2 }
    const number = canvasTexture(256, 256, (x) => { x.fillStyle = '#f4f3ef'; x.font = '600 200px Barlow, sans-serif'; x.textAlign = 'center'; x.textBaseline = 'middle'; x.fillText(String(g + 1), 128, 136) })
    const mark = new THREE.Mesh(new THREE.PlaneGeometry(0.7, 0.7), new THREE.MeshStandardMaterial({ map: number, transparent: true, roughness: 0.5 }))
    mark.rotation.set(-Math.PI / 2, 0, -Math.PI / 2); mark.position.set(X0 + 0.6, 0.003, z); scene.add(mark)
    const zoneMat = new THREE.MeshBasicMaterial({ transparent: true, depthWrite: false })
    look.zoneMats.push(zoneMat)
    const pool = new THREE.Mesh(new THREE.PlaneGeometry(length, 1.5), zoneMat)
    pool.rotation.x = -Math.PI / 2; pool.position.set(mid, 0.004, z); pool.renderOrder = 1; scene.add(pool)
    for (const [i, zone] of M.zones[g].entries()) { // a lamp above every bright zone, as the scenario lights it
      const next = M.zones[g][i + 1]?.start_mm ?? zone.start_mm + 800
      const x = ((zone.start_mm + next) / 2 - MM0) / 1000
      if (zone.light === 'bright' && x > X0 + 0.3 && x < X1 - 0.3) lamp(x, z)
    }
  }
}

function zoneTexture(g, night) { // the scenario's light zones painted as pools of light and shade
  return canvasTexture(1024, 32, (x, w, h) => {
    const toPx = (mm) => ((mm - MM0) / 1000 - X0) / (X1 - X0) * w
    const tone = night
      ? { dark: 'rgba(0,0,0,0.55)', dim: 'rgba(0,0,0,0.3)', normal: 'rgba(255,226,180,0.10)', bright: 'rgba(255,226,180,0.32)' }
      : { dark: 'rgba(20,18,16,0.46)', dim: 'rgba(20,18,16,0.22)', normal: 'rgba(255,255,255,0)', bright: 'rgba(255,248,232,0.2)' }
    const grad = x.createLinearGradient(0, 0, w, 0)
    const zones = M.zones[g]
    zones.forEach((zone, i) => {
      const a = clamp(toPx(zone.start_mm) / w, 0, 1), b = clamp(toPx(zones[i + 1]?.start_mm ?? 1e5) / w, 0, 1)
      if (b <= 0 || a >= 1) return
      grad.addColorStop(clamp(a + 0.004, 0, 1), tone[zone.light]); grad.addColorStop(clamp(b - 0.004, 0, 1), tone[zone.light])
    })
    x.fillStyle = grad; x.fillRect(0, 0, w, h)
    x.globalCompositeOperation = 'destination-in'
    const edge = x.createLinearGradient(0, 0, 0, h)
    edge.addColorStop(0, 'rgba(0,0,0,0)'); edge.addColorStop(0.3, 'rgba(0,0,0,1)'); edge.addColorStop(0.7, 'rgba(0,0,0,1)'); edge.addColorStop(1, 'rgba(0,0,0,0)')
    x.fillStyle = edge; x.fillRect(0, 0, w, h)
  })
}

look.lamps = []; look.cones = []
function lamp(x, z) {
  const housing = std(0x3a3f45, { roughness: 0.5, metalness: 0.4 })
  mesh(new THREE.CylinderGeometry(0.02, 0.02, 1.1, 6), housing, x, 5.8, z, scene, false)
  mesh(new THREE.CylinderGeometry(0.16, 0.3, 0.22, 20, 1, true), housing, x, 5.15, z, scene, false)
  const bulb = new THREE.MeshStandardMaterial({ color: 0xfff1d6, emissive: 0xffe2b0, emissiveIntensity: 1 })
  look.lamps.push(bulb)
  mesh(new THREE.CircleGeometry(0.28, 20), bulb, x, 5.04, z, scene, false).rotation.x = Math.PI / 2
  const beam = canvasTexture(4, 128, (c, w, h) => { const g = c.createLinearGradient(0, 0, 0, h); g.addColorStop(0, 'rgba(255,230,190,0)'); g.addColorStop(1, 'rgba(255,230,190,1)'); c.fillStyle = g; c.fillRect(0, 0, w, h) })
  const cone = new THREE.MeshBasicMaterial({ map: beam, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, side: THREE.DoubleSide, opacity: 0.1 })
  look.cones.push(cone)
  const m = new THREE.Mesh(new THREE.CylinderGeometry(0.28, 0.95, 5.0, 28, 1, true), cone)
  m.position.set(x, 5.04 - 2.5, z); scene.add(m)
}

function buildRacks() {
  const r = rng(11)
  const steel = std(0x8d949b, { roughness: 0.4, metalness: 0.55 })
  const beam = std(0x40464d, { roughness: 0.5, metalness: 0.3 })
  const kraft = std(0xc69c6d, { roughness: 0.85 })
  const posts = [], shelves = [], boxes = []
  const unit = (x0, z, length, depth, levels, height) => {
    for (const dx of [-length / 2, length / 2]) for (const dz of [-depth / 2, depth / 2]) posts.push([x0 + dx, height / 2, z + dz, 0.045, height, 0.045])
    for (const y of levels) {
      shelves.push([x0, y, z, length, 0.035, depth])
      let x = x0 - length / 2 + 0.06
      while (x < x0 + length / 2 - 0.2) {
        const w = 0.18 + r() * 0.34, h = 0.14 + r() * 0.24, d = depth * (0.55 + r() * 0.35)
        if (x + w > x0 + length / 2 - 0.04) break
        if (r() > 0.15) boxes.push([x + w / 2, y + 0.018 + h / 2, z + (r() - 0.5) * 0.06, w, h, d])
        x += w + 0.03 + r() * 0.08
      }
    }
  }
  for (let x = -5.6; x < 4.6; x += 2.75) unit(x, -4.15, 2.6, 0.95, [0.12, 1.12, 2.12], 2.9)
  for (let x = -5.9; x < -2.5; x += 1.75) unit(x, 3.15, 1.55, 0.5, [0.1, 0.52, 0.95], 1.12)
  const rails = []
  for (const z of [-0.85, 0.85]) { // low guard rails between the lanes keep every vehicle in view
    for (let x = X0 + 0.4; x <= X1 - 0.2; x += 1.2) rails.push([x, 0.2, z, 0.05, 0.4, 0.05])
    rails.push([(X0 + X1) / 2 + 0.1, 0.39, z, X1 - X0 - 0.6, 0.035, 0.035])
  }
  const pallets = [], loads = []
  for (const [x, z] of [[1.6, 3.2], [2.8, 3.25], [-6.0, -2.75], [4.3, 3.35]]) {
    pallets.push([x, 0.07, z, 1.0, 0.14, 0.8])
    for (let i = 0; i < 4; i++) loads.push([x - 0.25 + (i % 2) * 0.5, 0.14 + 0.16 + Math.floor(i / 2) * 0.32, z, 0.46, 0.3, 0.7])
  }
  const instanced = (list, material) => {
    const im = new THREE.InstancedMesh(new THREE.BoxGeometry(1, 1, 1), material, list.length)
    const m4 = new THREE.Matrix4(), q = new THREE.Quaternion(), s = new THREE.Vector3(), p = new THREE.Vector3()
    list.forEach((b, i) => im.setMatrixAt(i, m4.compose(p.set(b[0], b[1], b[2]), q, s.set(b[3], b[4], b[5]))))
    im.castShadow = im.receiveShadow = true; scene.add(im); return im
  }
  instanced(posts, steel); instanced(shelves, beam); instanced(boxes, kraft)
  instanced(rails, std(0xe0b21a, { roughness: 0.45 }))
  instanced(pallets, std(0xa98257, { roughness: 0.9 })); instanced(loads, std(0xd8d4cb, { roughness: 0.35 }))
}

function terminal(x, z, name, height = 1.45) {
  const body = std(0xdfe2e5, { roughness: 0.4 })
  const dark = std(0x2b3035, { roughness: 0.5 })
  mesh(new THREE.CylinderGeometry(0.05, 0.12, height - 0.25, 12), dark, x, (height - 0.25) / 2, z, scene)
  mesh(rbox(0.42, 0.3, 0.12, 0.02), body, x, height - 0.1, z, scene)
  const screen = new THREE.MeshStandardMaterial({ color: 0x0f1a24, emissive: 0x3d8bd6, emissiveIntensity: 0.6, roughness: 0.2 })
  mesh(new THREE.PlaneGeometry(0.34, 0.2), screen, x, height - 0.09, z + (z < 0 ? 0.062 : -0.062), scene, false).rotation.y = z < 0 ? 0 : Math.PI
  antenna(name, x, height + 0.05, z)
  const t = tag(name.replace('bg', '背景站 ').replace(/\d$/, (d) => +d + 1), 'dim'); t.position.set(x, height + 0.42, z); scene.add(t)
}

function antenna(name, x, y, z, parent = scene) {
  const rod = std(0x2b3035, { roughness: 0.5 })
  mesh(new THREE.CylinderGeometry(0.008, 0.008, 0.26, 8), rod, x, y + 0.13, z, parent, false)
  const tip = new THREE.MeshBasicMaterial({ color: 0x9aa2ab, toneMapped: false })
  const m = mesh(new THREE.SphereGeometry(0.03, 14, 10), tip, x, y + 0.28, z, parent, false)
  antennas[name] = { mesh: m, material: tip, glow: 0, color: new THREE.Color(), world: new THREE.Vector3() }
}

function buildStations() {
  terminal(-3.4, -2.75, 'bg0'); terminal(-3.4, 2.75, 'bg1'); terminal(3.4, -2.75, 'bg2'); terminal(3.4, 2.75, 'bg3')
  const cab = std(0x23272c, { roughness: 0.35, metalness: 0.3 })
  mesh(rbox(0.65, 2.1, 0.8, 0.03), cab, 6.9, 1.05, -3.55, scene)
  const leds = new THREE.MeshBasicMaterial({ color: 0x00b894, toneMapped: false })
  for (let i = 0; i < 8; i++) mesh(new THREE.BoxGeometry(0.4, 0.015, 0.01), leds, 6.9, 0.5 + i * 0.18, -3.14, scene, false)
  antenna('sink', 6.9, 2.1, -3.55)
  const t = tag('车间服务器', 'dim'); t.position.set(6.9, 2.75, -3.55); scene.add(t)

  // access point and arbiter, hanging above the middle aisle
  const white = std(0xf3f3f1, { roughness: 0.3, envMapIntensity: 0.8 })
  ap = new THREE.Group(); ap.position.set(...AP_POS); scene.add(ap)
  mesh(new THREE.CylinderGeometry(0.015, 0.015, 3.0, 8), std(0x2b3035), 0, 1.55, 0, ap, false)
  mesh(new THREE.CylinderGeometry(0.34, 0.36, 0.09, 40), white, 0, 0, 0, ap)
  apRing = new THREE.MeshBasicMaterial({ color: 0xffffff, toneMapped: false })
  const ring = new THREE.Mesh(new THREE.TorusGeometry(0.35, 0.016, 10, 64), apRing)
  ring.rotation.x = Math.PI / 2; ring.position.y = -0.05; ap.add(ring)
  antennas.arbiter = { mesh: ring, material: apRing, glow: 0, color: new THREE.Color(), world: v3(AP_POS[0], AP_POS[1] - 0.05, 0) }
  const t2 = tag('接入点 · 仲裁器'); t2.position.set(0, 0.42, 0); ap.add(t2)
}

function buildAssembly() {
  const grey = std(0x40464d, { roughness: 0.45, metalness: 0.35 })
  const white = std(0xeceae5, { roughness: 0.35 })
  const AX = 6.0
  mesh(rbox(1.6, 1.0, 6.2, 0.05), grey, AX, 0.5, 0, scene)
  mesh(rbox(1.5, 0.18, 6.0, 0.04), white, AX, 1.09, 0, scene)
  for (const z of LANE_Z) { // a docking bay at the end of every lane
    mesh(new THREE.BoxGeometry(0.06, 0.5, 0.9), std(0x2b3035), AX - 0.82, 0.25, z, scene)
    mesh(new THREE.BoxGeometry(0.02, 0.06, 0.9), std(0xf0b400, { roughness: 0.4 }), AX - 0.86, 0.52, z, scene, false)
  }
  const arm = new THREE.Group(); arm.position.set(AX, 1.18, 0); scene.add(arm)
  const orange = std(0xe96b2c, { roughness: 0.35, metalness: 0.1 })
  mesh(new THREE.CylinderGeometry(0.22, 0.26, 0.2, 28), grey, 0, 0.1, 0, arm)
  const turret = new THREE.Group(); turret.position.y = 0.2; arm.add(turret)
  mesh(new THREE.CylinderGeometry(0.16, 0.18, 0.3, 24), orange, 0, 0.15, 0, turret)
  const upper = new THREE.Group(); upper.position.y = 0.3; turret.add(upper)
  mesh(rbox(0.16, 0.85, 0.16, 0.05), orange, 0, 0.42, 0, upper)
  const fore = new THREE.Group(); fore.position.y = 0.85; upper.add(fore)
  mesh(rbox(0.13, 0.7, 0.13, 0.04), orange, 0, 0.34, 0, fore)
  mesh(new THREE.CylinderGeometry(0.06, 0.06, 0.12, 16), grey, 0, 0.72, 0, fore)
  look.robot = { turret, upper, fore }
  const tower = new THREE.Group(); tower.position.set(AX - 0.5, 1.18, 2.8); scene.add(tower)
  mesh(new THREE.CylinderGeometry(0.02, 0.02, 0.5, 8), grey, 0, 0.25, 0, tower)
  for (const [i, c] of [0x00b894, 0xf2a600, 0xd94141].entries()) mesh(new THREE.CylinderGeometry(0.06, 0.06, 0.1, 16), new THREE.MeshStandardMaterial({ color: c, emissive: c, emissiveIntensity: i ? 0.05 : 0.9 }), 0, 0.55 + i * 0.105, 0, tower, false)
  const t = tag('装配工位', 'dim'); t.position.set(AX, 2.7, 0); scene.add(t)
}

const hazard = () => canvasTexture(128, 16, (x) => { x.fillStyle = '#16181b'; x.fillRect(0, 0, 128, 16); x.fillStyle = '#f0b400'; for (let i = -16; i < 128; i += 16) { x.beginPath(); x.moveTo(i, 16); x.lineTo(i + 8, 0); x.lineTo(i + 16, 0); x.lineTo(i + 8, 16); x.fill() } })
let contact
function makeAGV(g, leader) {
  const root = new THREE.Group(); root.position.z = LANE_Z[g]; scene.add(root)
  contact ??= new THREE.MeshBasicMaterial({ map: canvasTexture(64, 64, (x) => { const r = x.createRadialGradient(32, 32, 4, 32, 32, 32); r.addColorStop(0, 'rgba(0,0,0,0.55)'); r.addColorStop(1, 'rgba(0,0,0,0)'); x.fillStyle = r; x.fillRect(0, 0, 64, 64) }, false), transparent: true, depthWrite: false })
  const shade = new THREE.Mesh(new THREE.PlaneGeometry(1.0, 0.7), contact)
  shade.rotation.x = -Math.PI / 2; shade.position.y = 0.005; shade.renderOrder = 1; root.add(shade)
  const susp = new THREE.Group(); root.add(susp)
  const graphite = std(0x2c3136, { roughness: 0.5, metalness: 0.2 })
  const shell = new THREE.MeshPhysicalMaterial({ color: leader ? 0xf4f4f1 : 0xe9ebee, roughness: 0.28, clearcoat: 0.8, clearcoatRoughness: 0.2 })
  mesh(rbox(0.72, 0.14, 0.48, 0.04), graphite, 0, 0.13, 0, susp)
  mesh(rbox(0.7, 0.06, 0.46, 0.025), shell, 0, 0.215, 0, susp)
  const stripe = std(0xffffff, { map: hazard(), roughness: 0.5 })
  for (const s of [-1, 1]) mesh(new THREE.BoxGeometry(0.025, 0.06, 0.44), stripe, s * 0.365, 0.11, 0, susp, false)
  const led = new THREE.MeshBasicMaterial({ color: 0xdfe6ee, toneMapped: false })
  for (const s of [-1, 1]) mesh(new THREE.BoxGeometry(0.56, 0.014, 0.006), led, 0, 0.16, s * 0.243, susp, false)
  const lidar = mesh(new THREE.CylinderGeometry(0.045, 0.05, 0.05, 20), graphite, 0.25, 0.27, 0, susp)
  mesh(new THREE.BoxGeometry(0.02, 0.012, 0.03), new THREE.MeshBasicMaterial({ color: 0x9fd0ff, toneMapped: false }), 0.045, 0, 0, lidar, false)
  const name = (leader ? 'leader' : 'follower') + g
  antenna(name, -0.27, 0.245, 0.17, susp)
  const number = canvasTexture(128, 64, (x) => { x.fillStyle = '#2c3136'; x.font = '600 44px Barlow, sans-serif'; x.textBaseline = 'middle'; x.fillText(`${g + 1}${leader ? 'A' : 'B'}`, 10, 34) })
  for (const s of [-1, 1]) { const p = mesh(new THREE.PlaneGeometry(0.16, 0.08), new THREE.MeshStandardMaterial({ map: number, transparent: true }), -0.12, 0.215, s * 0.2311, susp, false); p.rotation.y = s > 0 ? 0 : Math.PI }
  const wheels = []
  const tyre = std(0x16181b, { roughness: 0.8 }), hub = std(0xb5bbc1, { roughness: 0.3, metalness: 0.7 })
  for (const sx of [-1, 1]) for (const sz of [-1, 1]) {
    const w = new THREE.Group(); w.position.set(sx * 0.24, 0.065, sz * 0.215); root.add(w)
    const t = mesh(new THREE.CylinderGeometry(0.065, 0.065, 0.05, 24), tyre, 0, 0, 0, w); t.rotation.x = Math.PI / 2
    const h = mesh(new THREE.BoxGeometry(0.075, 0.018, 0.052), hub, 0, 0, 0, w, false); h.rotation.z = 0.3
    wheels.push(w)
  }
  const v = { g, leader, root, susp, led, wheels, lidar, name, pitch: 0, pitchV: 0, sway: 0, swayV: 0 }
  if (leader) {
    mesh(new THREE.BoxGeometry(0.06, 0.05, 0.09), graphite, 0.38, 0.12, 0, susp)
    const flashMat = new THREE.MeshBasicMaterial({ color: 0xcfe6ff, transparent: true, opacity: 0, depthWrite: false, blending: THREE.AdditiveBlending, side: THREE.DoubleSide, toneMapped: false })
    const cone = new THREE.Mesh(new THREE.ConeGeometry(0.1, 0.1, 4, 1, true), flashMat)
    cone.rotation.y = Math.PI / 4; cone.position.set(0.4, 0.05, 0); susp.add(cone)
    const foot = new THREE.Mesh(new THREE.PlaneGeometry(0.16, 0.12), flashMat)
    foot.rotation.x = -Math.PI / 2; foot.position.set(0.4, 0.004, 0); root.add(foot)
    v.flash = flashMat
  } else {
    const cargo = new THREE.Group(); cargo.position.y = 0.245; susp.add(cargo)
    const crate = std(0xc69c6d, { roughness: 0.85 }), bin = std(0x2f6fb0, { roughness: 0.55 })
    mesh(rbox(0.38, 0.2, 0.32, 0.015), crate, -0.08, 0.1, 0, cargo)
    mesh(rbox(0.26, 0.15, 0.24, 0.015), crate, -0.1, 0.275, 0.01, cargo)
    mesh(rbox(0.2, 0.12, 0.3, 0.02), bin, 0.22, 0.06, 0, cargo)
    v.cargo = cargo
  }
  const label = tag(`${g + 1} 组${leader ? '引导车' : '跟随车'}`)
  label.position.set(0, 0.78, 0); root.add(label)
  v.label = label
  return v
}

function makeGhost() { // where the follower believes its leader is, from the last fused measurement: an outline only
  const g = new THREE.Group(); g.position.y = 0.15; scene.add(g)
  const edges = new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.BoxGeometry(0.76, 0.3, 0.52)), new THREE.LineBasicMaterial({ color: 0x257de0, transparent: true, opacity: 0.9, toneMapped: false }))
  edges.renderOrder = 2; g.add(edges)
  const label = tag('跟随车估计的引导车位置', 'dim'); label.position.set(0, 0.32, 0); g.add(label)
  g.userData.label = label
  return g
}

function glowTexture(ring = false) {
  return canvasTexture(64, 64, (x) => {
    const g = x.createRadialGradient(32, 32, 0, 32, 32, 32)
    if (ring) { g.addColorStop(0.55, 'rgba(255,255,255,0)'); g.addColorStop(0.78, 'rgba(255,255,255,1)'); g.addColorStop(1, 'rgba(255,255,255,0)') }
    else { g.addColorStop(0, 'rgba(255,255,255,1)'); g.addColorStop(0.25, 'rgba(255,255,255,0.85)'); g.addColorStop(1, 'rgba(255,255,255,0)') }
    x.fillStyle = g; x.fillRect(0, 0, 64, 64)
  }, false)
}

function points(count, size, texture) {
  const geometry = new THREE.BufferGeometry()
  geometry.setAttribute('position', new THREE.BufferAttribute(new Float32Array(count * 3), 3).setUsage(THREE.DynamicDrawUsage))
  geometry.setAttribute('color', new THREE.BufferAttribute(new Float32Array(count * 4), 4).setUsage(THREE.DynamicDrawUsage))
  geometry.setDrawRange(0, 0)
  const material = new THREE.PointsMaterial({ size, map: texture, vertexColors: true, transparent: true, depthWrite: false, toneMapped: false })
  const p = new THREE.Points(geometry, material); p.frustumCulled = false; p.renderOrder = 3; scene.add(p)
  return { p, pos: geometry.attributes.position, col: geometry.attributes.color, n: 0, count }
}

function buildRadio() {
  // the channel's FIFO hangs from the ceiling as a train: each car is a queued frame, its length its airtime,
  // its distance from the access point the time until it starts
  railEnd = -6.0
  qScale = (RAIL0 - railEnd) / Math.max(M.maxQueue, 20000)
  const rail = std(0x2b3035, { roughness: 0.5, metalness: 0.4 })
  mesh(new THREE.BoxGeometry(RAIL0 - railEnd, 0.025, 0.05), rail, (RAIL0 + railEnd) / 2, RAIL_Y + 0.09, 0, scene, false)
  for (let x = -0.6; x > railEnd; x -= 2.2) mesh(new THREE.CylinderGeometry(0.008, 0.008, 6.35 - RAIL_Y, 6), rail, x, (6.35 + RAIL_Y) / 2 + 0.05, 0, scene, false)
  for (let ms = 10; RAIL0 - ms * 1000 * qScale > railEnd; ms += 10) {
    const x = RAIL0 - ms * 1000 * qScale
    mesh(new THREE.BoxGeometry(0.008, 0.06, 0.07), rail, x, RAIL_Y + 0.13, 0, scene, false)
    const t = tag(`${ms} ms`, 'dim'); t.position.set(x, RAIL_Y + 0.3, 0); scene.add(t)
  }
  const t = tag('信道队列 · 等待时间', 'dim'); t.position.set(railEnd + 0.2, RAIL_Y + 0.3, 0); scene.add(t)
  queueMesh = new THREE.InstancedMesh(new THREE.BoxGeometry(1, 1, 1), new THREE.MeshBasicMaterial({ toneMapped: false }), 160)
  queueMesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage)
  queueMesh.setColorAt(0, new THREE.Color(KIND[1])) // create the colour buffer before the first compile
  queueMesh.count = 0; queueMesh.frustumCulled = false; scene.add(queueMesh)
  const glow = glowTexture(), ring = glowTexture(true)
  heads = points(8, 0.34, glow)
  trail = points(4000, 0.085, glow)
  bursts = points(48, 0.6, ring)
  pulses = points(8, 0.9, ring)
}

function applyLook() {
  const night = document.documentElement.dataset.theme ? document.documentElement.dataset.theme === 'dark' : matchMedia('(prefers-color-scheme: dark)').matches
  const L = night
    ? { bg: 0x0b0e12, fog: 0x0b0e12, hemi: [0x5b6b86, 0x14161a, 0.45], sun: [0xa9bde0, 0.35], floor: 0x6a6b6d, wall: 0x2f3338, slab: 0x1b1e22, lamp: 2.2, cone: 0.16, glass: [0x0f1a2a, 0.15], env: 0.22, exposure: 1.1 }
    : { bg: 0xe6e1d6, fog: 0xe6e1d6, hemi: [0xe4eef9, 0xa8987f, 0.55], sun: [0xffeacc, 2.7], floor: 0xbcb4a6, wall: 0xe3ded4, slab: 0x857f76, lamp: 0.8, cone: 0.035, glass: [0xd9e6f2, 0.7], env: 0.5, exposure: 1.0 }
  scene.background = new THREE.Color(L.bg)
  scene.fog = new THREE.Fog(L.fog, 24, 62)
  hemi.color.set(L.hemi[0]); hemi.groundColor.set(L.hemi[1]); hemi.intensity = L.hemi[2]
  sun.color.set(L.sun[0]); sun.intensity = L.sun[1]
  look.floor.color.set(L.floor); look.wall.color.set(L.wall); look.slab.color.set(L.slab)
  look.floor.envMapIntensity = L.env
  look.glass.emissive.set(L.glass[0]); look.glass.emissiveIntensity = L.glass[1]
  for (const m of look.lamps) m.emissiveIntensity = L.lamp
  for (const m of look.cones) m.opacity = L.cone
  look.zoneMats.forEach((m, g) => { m.map?.dispose(); m.map = zoneTexture(g, night); m.needsUpdate = true })
  for (const set of [heads, trail, bursts, pulses]) { set.p.material.blending = night ? THREE.AdditiveBlending : THREE.NormalBlending; set.p.material.needsUpdate = true }
  renderer.toneMappingExposure = L.exposure
  look.night = night
}

// ---------- simulation state per frame ----------------------------------------------------------
const tmpA = new THREE.Vector3(), tmpB = new THREE.Vector3(), tmpP = new THREE.Vector3(), tmpC = new THREE.Color()
const m4 = new THREE.Matrix4(), quat = new THREE.Quaternion(), scl = new THREE.Vector3()
const kindColors = KIND.map((c) => new THREE.Color(c))
let lastT = -1, realClock = 0

function sampleOffset(g) { return (2 * g + 1) * M.meta.period_us / (2 * M.meta.groups) | 0 }
function frameAt(arm, g, t) { // the latest sensing frame taken at or before t
  const k = Math.floor((t - sampleOffset(g)) / M.meta.period_us)
  return k >= 0 ? M.arms[arm].frames[g][Math.min(k, M.meta.ticks - 1)] : null
}
function tickAt(arm, g, t) { const k = Math.floor(t / M.meta.period_us); return M.arms[arm].ticks[g][clamp(k, 0, M.meta.ticks - 1)] }

function updateVehicles(t, dtSim, jumped) {
  const a = M.arms[state.arm], gap = M.meta.gap_mm
  for (let g = 0; g < M.meta.groups; g++) {
    const L = kin(a.paths[2 * g], t), F = kin(a.paths[2 * g + 1], t)
    const ep = L[0] - F[0] - gap
    const shown = [L[0], L[0] - gap - state.mag * ep]
    const states = [L, F]
    for (const role of [0, 1]) {
      const v = vehicles[2 * g + role], s = states[role]
      v.root.position.x = (shown[role] - MM0) / 1000
      for (const w of v.wheels) w.rotation.z = -(s[0] / 1000) / 0.065
      v.lidar.rotation.y = t / 1e6 * Math.PI * 2 * 10
      // springs in simulated seconds: the nose dips on braking, the cargo leans against the acceleration
      const acc = s[2] / 1000
      const pitchTarget = acc * 0.022, swayTarget = -acc * 0.05
      if (jumped) { v.pitch = pitchTarget; v.pitchV = 0; v.sway = swayTarget; v.swayV = 0 }
      else for (let left = dtSim; left > 0; left -= 0.002) {
        const h = Math.min(0.002, left), wn = 2 * Math.PI * 2.6, ws = 2 * Math.PI * 1.4
        v.pitchV += (wn * wn * (pitchTarget - v.pitch) - 2 * 0.35 * wn * v.pitchV) * h; v.pitch += v.pitchV * h
        v.swayV += (ws * ws * (swayTarget - v.sway) - 2 * 0.18 * ws * v.swayV) * h; v.sway += v.swayV * h
      }
      v.susp.rotation.z = v.pitch
      v.susp.position.y = -Math.abs(v.pitch) * 0.08
      if (v.cargo) v.cargo.rotation.z = v.sway
    }
    // leader: camera flash at its sample, LED blue while the sensing job runs
    const leader = vehicles[2 * g], fr = frameAt(state.arm, g, t)
    if (fr) {
      const age = t - fr[4], ready = fr[15]?.[0]?.[0] ?? fr[4]
      leader.flash.opacity = clamp(1 - age / 1200, 0, 1) * 0.85
      leader.led.color.set(t < ready ? KIND[0] : '#dfe6ee')
    }
    // follower: LED flashes at every control tick; the ghost shows its estimate of the leader
    const tk = tickAt(state.arm, g, t), follower = vehicles[2 * g + 1]
    const sinceTick = t - tk[4]
    follower.led.color.set(sinceTick < 900 ? '#ffffff' : '#dfe6ee')
    const Lk = kin(a.paths[2 * g], tk[4])
    ghosts[g].position.set((L[0] + state.mag * (tk[8] - Lk[0]) - MM0) / 1000, 0.15, LANE_Z[g])
    const close = activeShot === 'chase' || activeShot === 'low'
    ghosts[g].visible = g === state.group
    ghosts[g].userData.label.visible = g === state.group && close
    leader.label.visible = follower.label.visible = g === state.group && !close
    for (const v of [leader, follower]) v.root.updateMatrixWorld()
  }
}

function updateRadio(t, dtSim) {
  const a = M.arms[state.arm]
  for (const k in antennas) antennas[k].mesh.getWorldPosition(antennas[k].world)
  // queue train
  const first = lastAtMost(a.start, t) + 1 // first frame that has not started
  const last = lastAtMost(a.reg, t)        // last frame registered so far
  let n = 0
  for (let i = first; i <= last && n < queueMesh.instanceMatrix.count; i++) {
    const front = RAIL0 - (a.start[i] - t) * qScale, length = (a.end[i] - a.start[i]) * qScale
    if (front - length < railEnd) break
    const len = Math.max(0.012, length - 0.012)
    queueMesh.setMatrixAt(n, m4.compose(tmpP.set(front - length / 2, RAIL_Y, 0), quat, scl.set(len, 0.13, 0.16)))
    queueMesh.setColorAt(n, kindColors[a.cat[i]])
    n++
  }
  queueMesh.count = n
  queueMesh.instanceMatrix.needsUpdate = true
  if (queueMesh.instanceColor) queueMesh.instanceColor.needsUpdate = true
  const waiting = Math.max(0, last - first + 1)
  $('queue').textContent = waiting ? `${waiting} 帧 · ${((a.end[last] - t) / 1000).toFixed(1)} ms` : '空闲'

  // frames on the air now, and the ones that just finished, as comets along arcs
  const window = clamp(dtSim * 1e6 * 5, 400, 24000)
  heads.n = trail.n = bursts.n = 0
  for (const k in antennas) antennas[k].glow *= 0.85
  let i = lastAtMost(a.start, t)
  let onAir = -1
  for (; i >= 0 && trail.n < trail.count - 24; i--) {
    if (a.end[i] < t - window) { if (a.start[i] < t - window - 3000) break; continue }
    const r = a.air[i], cat = a.cat[i], color = kindColors[cat]
    const src = antennas[r[4]], dst = antennas[r[5][0]]
    if (!src || !dst) continue
    const u = clamp((t - a.start[i]) / (a.end[i] - a.start[i]), 0, 1)
    const fade = u < 1 ? 1 : 1 - (t - a.end[i]) / window
    const d = src.world.distanceTo(dst.world), h = 0.3 + 0.16 * d
    const steps = u < 1 ? 22 : 10
    for (let s = 0; s <= steps; s++) {
      const w = u < 1 ? u - 0.4 * (1 - s / steps) : s / steps
      if (w < 0) continue
      arc(src.world, dst.world, h, w, tmpP)
      push(trail, tmpP, color, (u < 1 ? 0.15 + 0.85 * s / steps : 0.35) * fade)
    }
    if (u < 1) {
      onAir = i
      arc(src.world, dst.world, h, u, tmpP); push(heads, tmpP, color, 1)
      src.glow = 1; src.color.copy(color)
    } else if (t - a.end[i] < window && (cat === 0 || cat === 2)) {
      push(bursts, dst.world, color, fade * 0.9); dst.glow = Math.max(dst.glow, fade); dst.color.copy(color)
    }
  }
  for (const set of [heads, trail, bursts]) commit(set)
  for (const k in antennas) {
    const an = antennas[k]
    an.material.color.copy(tmpC.set(0x9aa2ab).lerp(an.glow > 0.02 ? an.color : tmpC, an.glow))
  }
  apRing.color.copy(onAir >= 0 ? kindColors[a.cat[onAir]] : tmpC.set(look.night ? 0x8aa0b8 : 0xc9d2dc))
  // control tick pulses under the followers
  pulses.n = 0
  const since = t % M.meta.period_us
  if (state.speed <= 0.1 && since < 2500) for (let g = 0; g < M.meta.groups; g++) {
    tmpP.copy(vehicles[2 * g + 1].root.position); tmpP.y = 0.03
    push(pulses, tmpP, tmpC.set(look.night ? 0xffffff : 0x15181c), 0.6 * (1 - since / 2500))
  }
  commit(pulses)
  return onAir
}

function arc(a, b, h, u, out) {
  const s = 1 - u, mx = (a.x + b.x) / 2, my = Math.max(a.y, b.y) + h, mz = (a.z + b.z) / 2
  return out.set(s * s * a.x + 2 * s * u * mx + u * u * b.x, s * s * a.y + 2 * s * u * my + u * u * b.y, s * s * a.z + 2 * s * u * mz + u * u * b.z)
}
function push(set, p, color, alpha) {
  if (set.n >= set.count) return
  set.pos.setXYZ(set.n, p.x, p.y, p.z); set.col.setXYZW(set.n, color.r, color.g, color.b, alpha); set.n++
}
function commit(set) { set.p.geometry.setDrawRange(0, set.n); set.pos.needsUpdate = true; set.col.needsUpdate = true }

// ---------- cameras -----------------------------------------------------------------------------
const goal = { pos: v3(0, 0, 0), target: v3(0, 0, 0) }
const AUTO = ['overview', 'chase', 'ap', 'low', 'top']
let autoIndex = 0, autoClock = 0
function shotGoal(name, time) {
  const g = state.group, z = LANE_Z[g]
  const f = vehicles[2 * g + 1].root.position, l = vehicles[2 * g].root.position
  switch (name) {
    case 'overview': { const a = -0.62 + Math.sin(time * 0.05) * 0.2; goal.pos.set(Math.sin(a) * 10.5 - 0.4, 5.6, Math.cos(a) * 10.5); goal.target.set(-0.4, 1.0, -0.2); break }
    case 'chase': goal.pos.set(f.x - 2.0, 1.05, z + 1.0); goal.target.set((f.x + l.x) / 2 + 0.3, 0.32, z); break
    case 'low': goal.pos.set(f.x - 0.9, 0.24, z + 0.5); goal.target.set(l.x + 0.5, 0.34, z - 0.1); break
    case 'ap': goal.pos.set(2.1, 2.1, 4.1); goal.target.set(-0.8, 2.85, -0.4); break
    case 'key': goal.pos.set(-0.9, 5.6, 6.2); goal.target.set(-0.4, 1.7, -0.9); break
    case 'top': goal.pos.set(-0.3, 12.5, 0.6); goal.target.set(-0.3, 0, 0); break
  }
}
function setShot(name) {
  state.shot = name
  for (const b of document.querySelectorAll('#views button')) b.setAttribute('aria-pressed', String(b.dataset.shot === name))
  if (name === 'auto') { autoIndex = 0; autoClock = 0 }
}
let activeShot = 'overview'
function updateCamera(dtReal) {
  activeShot = state.shot
  if (state.shot === 'free') { controls.update(); return }
  let name = state.shot
  if (name === 'auto') {
    autoClock += dtReal
    if (autoClock > 9) { autoClock = 0; autoIndex = (autoIndex + 1) % AUTO.length }
    name = activeShot = AUTO[autoIndex]
  }
  shotGoal(name, realClock)
  const k = 1 - Math.exp(-dtReal * (name === 'chase' || name === 'low' ? 3.5 : 1.6))
  camera.position.lerp(goal.pos, k)
  controls.target.lerp(goal.target, k)
  camera.lookAt(controls.target)
}

// ---------- HUD ---------------------------------------------------------------------------------
const strip = $('strip'), sctx = strip.getContext('2d')
const cam = $('camview'), cctx = cam.getContext('2d'), camImage = cctx.createImageData(320, 240)
let camKey = ''

function drawStrip(t) {
  const dpr = Math.min(devicePixelRatio, 2), W = strip.clientWidth, H = strip.clientHeight
  if (strip.width !== W * dpr) { strip.width = W * dpr; strip.height = H * dpr }
  sctx.setTransform(dpr, 0, 0, dpr, 0, 0)
  sctx.clearRect(0, 0, W, H)
  const ink = getComputedStyle(document.body).color
  const span = SPAN[state.speed] ?? 40e3, t0 = t - span * 0.75, t1 = t + span * 0.25
  const left = 76, x = (u) => left + (u - t0) / (t1 - t0) * (W - left)
  sctx.font = '13px Barlow, "PingFang SC", "Microsoft YaHei", sans-serif'; sctx.textBaseline = 'middle'
  for (let arm = 0; arm < 2; arm++) {
    const a = M.arms[arm], y = 6 + arm * 29, h = 22
    sctx.globalAlpha = arm === state.arm ? 1 : 0.4
    sctx.fillStyle = ink; sctx.fillText(ARM_NAME[arm], 0, y + h / 2)
    for (let i = Math.max(0, lastAtMost(a.start, t0) - 1); i < a.start.length && a.start[i] < t1; i++) {
      if (a.end[i] < t0) continue
      const x0 = Math.max(left, x(a.start[i])), x1 = Math.min(W, x(a.end[i]))
      if (x1 - x0 <= 0) continue
      sctx.fillStyle = KIND[a.cat[i]]
      sctx.fillRect(x0, y, Math.max(1, x1 - x0 - 0.5), h)
    }
  }
  sctx.globalAlpha = 0.35; sctx.fillStyle = ink
  for (let k = Math.ceil(t0 / M.meta.period_us); k * M.meta.period_us < t1; k++) sctx.fillRect(x(k * M.meta.period_us), 0, 1, H)
  sctx.globalAlpha = 1
  sctx.fillRect(x(t) - 1, 0, 2, H)
}

function profileLevels(position, gain, contrast, blurPx) { // vision.profile, column by column
  const P = 32, px = 0.5, left = position - 320 * px / 2, widen = blurPx * px / 2
  const darkBefore = (u) => { const whole = Math.floor(u / P), rest = u - whole * P; return whole * P / 2 + Math.min(rest, P / 2) }
  const light = gain, dark = gain * (1 - contrast), out = new Float32Array(320)
  for (let c = 0; c < 320; c++) {
    const a = left + c * px - widen, b = left + (c + 1) * px + widen
    out[c] = light - (light - dark) * (darkBefore(b) - darkBefore(a)) / (b - a)
  }
  return out
}

function drawCamera(t) {
  if (!cam.offsetParent) return // the panel is hidden on small screens
  const g = state.group, fr = frameAt(state.arm, g, t)
  $('camtitle').textContent = `第 ${g + 1} 组引导车的相机`
  if (!fr) return
  const key = `${state.arm}/${g}/${fr[3]}`
  if (key !== camKey) {
    camKey = key
    const [light, blur, noise] = fr[6].split('-')
    const speed = kin(M.arms[state.arm].paths[2 * g], fr[4])[1]
    const levels = profileLevels(fr[5], M.meta.light_gain[light], M.meta.contrast, M.meta.defocus_px + Math.abs(speed) * M.meta.exposure_s / 0.5)
    const r = rng(fr[3] * 7919 + g * 104729), sigma = M.meta.noise_level[noise], d = camImage.data
    for (let y = 0; y < 240; y++) for (let x = 0; x < 320; x++) {
      const n = (r() + r() + r() + r() + r() + r() - 3) * 1.41 * sigma
      const v = clamp(Math.round(levels[x] + n), 0, 255), o = (y * 320 + x) * 4
      d[o] = d[o + 1] = d[o + 2] = v; d[o + 3] = 255
    }
    cctx.putImageData(camImage, 0, 0)
    cctx.fillStyle = KIND[0]; cctx.fillRect(159, 0, 2, 240)
    $('cframe').textContent = `第 ${fr[3]} 帧 · ${(fr[4] / 1000).toFixed(1)} ms`
    $('cbin').textContent = `${LIGHT[light]} · ${BLUR[blur]} · ${NOISE[noise]}`
    const action = fr[7], svc = action === 'fast' ? fr[8] : action === 'precise' ? fr[9] : fr[10]
    $('cpath').textContent = `${PATH[action] ?? action} · ${svc} µs`
    $('cerr').textContent = fr[12] == null ? '失败' : `${fmtSigned(fr[12], 4)} mm`
    $('cfast').textContent = fr[11] == null ? '失败' : `${fmtSigned(fr[11], 3)} mm`
  }
  $('cdeliv').textContent = fr[16] == null ? '未发送，被新帧取代' : t < fr[16] ? '排队或传输中' : `采样后 ${((fr[16] - fr[4]) / 1000).toFixed(2)} ms`
  const tk = tickAt(state.arm, g, t)
  $('cage').textContent = tk[9] == null ? '–' : `${((tk[4] - tk[9]) / 1000).toFixed(1)} ms 前`
}

function runningJ(arm, t) {
  const k = clamp(Math.floor(t / M.meta.period_us) + 1, 0, M.meta.ticks), counted = Math.max(0, k - M.meta.warmup_ticks) * M.meta.groups
  return counted ? M.arms[arm].cum[k] / counted : null
}

let beats = null
function keyBeats() { // the report's causal trace, told from the records alone
  const { group: g, frame: f, window_us: w } = M.meta.key, P = M.meta.period_us
  const fr = (arm) => M.arms[arm].frames[g][f]
  const sample = fr(0)[4], ready = fr(0)[15][0][0], d0 = fr(0)[16], d1 = fr(1)[16]
  const before = Math.floor(sample / P) * P, after = Math.ceil(d0 / P) * P
  const age = (arm, tick) => (tick - M.arms[arm].ticks[g][tick / P][9]) / 1000
  const isBackground = (r) => r[4].startsWith('bg') || r[5][0].startsWith('bg')
  const send = (arm) => { // how this frame got on the air in one arm
    const air = M.arms[arm].air
    const data = air.find((r) => r[3] === 'data' && r[4] === `leader${g}` && r[13] === f)
    const req = air.find((r) => r[2] === data[2].replace('.data', '.req'))
    if (req[6] < ready) return `${fmtMs(ready)} 结果就绪。一笔更早登记的发送事务正好快排到，第 ${f} 帧在数据发出前替换了里面的内容。`
    const last = air.filter((r) => r[3] === 'data' && r[4] === `leader${g}` && r[9] <= ready).pop()
    const ahead = air.filter((r) => r[6] <= req[6] && r[7] < req[7] && r[8] > req[6])
    const feedback = ahead.filter((r) => r[3] === 'feedback').length, background = ahead.filter(isBackground).length
    return `${fmtMs(ready)} 结果就绪。上一笔事务已在 ${fmtMs(last[9])} 送出第 ${last[13]} 帧，这次要重新申请：请求排在 ${feedback} 条反馈广播和 ${background} 个背景流量帧后面，等了 ${((req[7] - req[6]) / 1000).toFixed(1)} ms。`
  }
  const fresher = (tick) => {
    const a0 = age(0, tick), a1 = age(1, tick)
    return a1 < a0 ? `这一拍量化反馈臂的样本反而更新：${a1.toFixed(1)} ms 前，静默臂是 ${a0.toFixed(1)} ms 前。` : `静默臂用 ${a0.toFixed(1)} ms 前的样本，量化反馈臂只能用 ${a1.toFixed(1)} ms 前的。`
  }
  return { w, list: [
    [w[0], () => `报告里的因果轨迹：第 ${g + 1} 组、第 ${f} 帧。两臂的外部扰动和背景流量相同，量化反馈臂每拍给每组引导车多发一条反馈广播。`],
    [before, () => `${fmtMs(before)} 控制拍。${fresher(before)}`],
    [sample, () => `${fmtMs(sample)}：引导车拍下第 ${f} 帧，精路径处理 ${fr(0)[9]} µs。`],
    [ready, send],
    [d0, (arm) => arm === 0 ? `${fmtMs(d0)}：第 ${f} 帧送达跟随车。` : `静默臂的第 ${f} 帧此刻已经送达；这里的请求还在排队。`],
    [after, () => `${fmtMs(after)} 控制拍。${fresher(after)}`],
    [d1, () => `${fmtMs(d1)}：量化反馈臂的第 ${f} 帧才送达，比静默臂晚 ${((d1 - d0) / 1000).toFixed(2)} ms，错过了 ${fmtMs(after)} 的控制拍。`],
  ] }
}
function updateCaption(t) {
  beats ??= keyBeats()
  const el = $('caption'), [w0, w1] = beats.w
  if (t < w0 - 3000 || t > w1 + 15000) { el.classList.remove('on'); return }
  let text = beats.list[0][1](state.arm)
  for (const [at, fn] of beats.list) if (t >= at) text = fn(state.arm)
  if (el.textContent !== text) el.textContent = text
  el.classList.add('on')
}

function updateHUD(t) {
  $('clock').textContent = `${fmtMs(t)} · 第 ${Math.floor(t / M.meta.period_us)} 拍`
  const pct = t / 4e6 * 100
  $('fill').style.width = pct + '%'; $('knob').style.left = pct + '%'
  if (!scrubbing) $('time').value = String(Math.round(t))
  for (const arm of [0, 1]) { const j = runningJ(arm, t); $('j' + arm).textContent = j == null ? '预热中' : j.toFixed(4) }
  drawStrip(t)
  drawCamera(t)
  updateCaption(t)
}

function bindUI() {
  $('warm').style.width = M.meta.warmup_ticks * M.meta.period_us / 4e6 * 100 + '%'
  $('keymark').style.left = M.meta.key.window_us[0] / 4e6 * 100 + '%'
  $('j0').title = `回合 J ${M.arms[0].run.cost}`; $('j1').title = `回合 J ${M.arms[1].run.cost}`
  const press = (sel, attr, value) => { for (const b of document.querySelectorAll(sel)) b.setAttribute('aria-pressed', String(b.dataset[attr] === String(value))) }
  const setArm = (arm) => { state.arm = arm; $('arm0').setAttribute('aria-pressed', String(arm === 0)); $('arm1').setAttribute('aria-pressed', String(arm === 1)); camKey = ''; jump = true }
  $('arm0').onclick = () => setArm(0); $('arm1').onclick = () => setArm(1)
  for (const b of document.querySelectorAll('#views button')) b.onclick = () => setShot(b.dataset.shot)
  for (const b of document.querySelectorAll('#speeds button')) b.onclick = () => { state.speed = +b.dataset.speed; press('#speeds button', 'speed', state.speed) }
  for (const b of document.querySelectorAll('#cam .pick button')) b.onclick = () => { state.group = +b.dataset.group; press('#cam .pick button', 'group', state.group); camKey = ''; jump = true }
  const play = (on) => { state.playing = on; $('play').textContent = on ? '❚❚' : '▶'; $('play').setAttribute('aria-label', on ? '暂停' : '播放') }
  $('play').onclick = () => play(!state.playing)
  $('time').oninput = (e) => { state.t = +e.target.value; jump = true }
  $('time').onpointerdown = () => { scrubbing = true }
  addEventListener('pointerup', () => { scrubbing = false })
  $('mag').onclick = () => { state.mag = MAGS[(MAGS.indexOf(state.mag) + 1) % MAGS.length]; $('mag').textContent = '×' + state.mag }
  $('key').onclick = () => {
    state.t = M.meta.key.window_us[0] - 2000; jump = true
    state.speed = 0.001; press('#speeds button', 'speed', 0.001)
    state.group = M.meta.key.group; press('#cam .pick button', 'group', state.group); camKey = ''
    setArm(1); setShot('key'); play(true)
  }
  addEventListener('keydown', (e) => {
    if (e.target.closest?.('input') && e.key !== ' ') return
    if (e.key === ' ') { e.preventDefault(); play(!state.playing) }
    else if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') { state.t = clamp(state.t + (e.key === 'ArrowRight' ? 1 : -1) * M.meta.period_us, 0, 4e6 - 1); jump = true }
    else if (e.key === 'k' || e.key === 'K') $('key').click()
  })
  press('#speeds button', 'speed', state.speed); press('#cam .pick button', 'group', state.group)
  setArm(state.arm); setShot(state.shot); play(state.playing); $('mag').textContent = '×' + state.mag
}

// ---------- loop --------------------------------------------------------------------------------
let jump = true, scrubbing = false, prev = performance.now()
let failures = 0
function frame(now) {
  requestAnimationFrame(frame)
  try { step(now) } catch (error) { if (failures++ < 3) console.error(error) }
}
function step(now) {
  const dtReal = Math.min(0.1, (now - prev) / 1000); prev = now; realClock += dtReal
  const dtSim = state.playing ? dtReal * state.speed : 0
  if (state.playing) {
    state.t += dtSim * 1e6
    if (state.t >= 4e6 - 1) { state.t = 0; jump = true }
  }
  const t = state.t
  updateVehicles(t, dtSim, jump)
  updateRadio(t, Math.max(dtSim, 1e-5))
  const r = look.robot, s = t / 1e6
  r.turret.rotation.y = Math.sin(s * 1.3) * 0.9; r.upper.rotation.z = -0.5 + Math.sin(s * 1.7) * 0.25; r.fore.rotation.z = 1.2 + Math.sin(s * 2.1 + 1) * 0.35
  updateCamera(dtReal)
  if (Math.abs(t - lastT) > 0 || jump) updateHUD(t)
  jump = false; lastT = t
  renderer.render(scene, camera)
  labels.render(scene, camera)
}
}

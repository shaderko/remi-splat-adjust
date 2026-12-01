import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

const $ = (id) => document.getElementById(id);
const viewport = $('viewport');
const state = { session: null, points: null, meta: null, initial: null, busy: false };

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x080b13);
const camera = new THREE.PerspectiveCamera(45, 1, 0.001, 1000);
const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
renderer.outputColorSpace = THREE.SRGBColorSpace;
viewport.appendChild(renderer.domElement);

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.08;
controls.zoomSpeed = 0.85;
controls.rotateSpeed = 0.65;

const sprite = (() => {
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = 64;
  const ctx = canvas.getContext('2d');
  const gradient = ctx.createRadialGradient(32, 32, 0, 32, 32, 32);
  gradient.addColorStop(0, 'rgba(255,255,255,1)');
  gradient.addColorStop(0.45, 'rgba(255,255,255,0.95)');
  gradient.addColorStop(1, 'rgba(255,255,255,0)');
  ctx.fillStyle = gradient;
  ctx.fillRect(0, 0, 64, 64);
  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  return texture;
})();

function resize() {
  const box = viewport.getBoundingClientRect();
  const size = Math.max(320, Math.floor(Math.min(box.width, box.height)));
  renderer.setSize(size, size, false);
  camera.aspect = 1;
  camera.updateProjectionMatrix();
}
new ResizeObserver(resize).observe(viewport);
resize();

function setStatus(text, kind = '') {
  const el = $('status');
  el.textContent = text;
  el.className = `status ${kind}`;
}

function setBusy(busy, text = null) {
  state.busy = busy;
  if (text) setStatus(text, busy ? 'busy' : '');
  for (const id of ['renderBtn', 'fluxBtn', 'applyBtn', 'resetBtn', 'fitBtn']) {
    $(id).disabled = true;
  }
  if (!busy) updateButtons();
}

function updateButtons() {
  const s = state.session;
  $('renderBtn').disabled = state.busy || !s;
  $('fitBtn').disabled = state.busy || !s;
  $('fluxBtn').disabled = state.busy || !s?.render_url;
  $('applyBtn').disabled = state.busy || !s?.guide_url;
  $('resetBtn').disabled = state.busy || !s?.edited_url;
  $('downloadBtn').disabled = state.busy || !s?.edited_url;
}

async function api(url, options = {}) {
  const response = await fetch(url, options);
  let data = null;
  try { data = await response.json(); } catch { /* non-json error */ }
  if (!response.ok) {
    const detail = data?.detail || data?.message || response.statusText || 'Request failed';
    throw new Error(typeof detail === 'string' ? detail : JSON.stringify(detail));
  }
  return data;
}

function setCameraFromView(initial) {
  if (!initial?.view) return;
  const view = new THREE.Matrix4().fromArray(initial.view);
  const cameraToWorld = view.clone().invert();
  camera.matrixAutoUpdate = false;
  camera.matrix.copy(cameraToWorld);
  camera.matrix.decompose(camera.position, camera.quaternion, camera.scale);
  camera.matrixAutoUpdate = true;
  camera.updateMatrixWorld(true);
  controls.target.fromArray(initial.target || [0, 0, 0]);
  controls.update();
}

function fitCamera(meta) {
  if (!meta) return;
  const center = new THREE.Vector3().fromArray(meta.center);
  const radius = Math.max(meta.radius || 0.5, 0.01);
  camera.position.set(center.x, center.y + radius * 1.25, center.z + radius * 2.6);
  camera.lookAt(center);
  controls.target.copy(center);
  controls.minDistance = radius * 0.25;
  controls.maxDistance = radius * 25;
  controls.update();
}

function disposePoints() {
  if (!state.points) return;
  scene.remove(state.points);
  state.points.geometry.dispose();
  state.points.material.dispose();
  state.points = null;
}

async function loadPoints(metaUrl, binUrl) {
  const meta = await api(metaUrl);
  const response = await fetch(`${binUrl}?v=${Date.now()}`);
  if (!response.ok) throw new Error('Could not load the 3D points');
  const buffer = await response.arrayBuffer();
  const values = new Float32Array(buffer);
  const count = meta.count;
  if (values.length < count * 6) throw new Error('Point buffer is incomplete');
  const positions = values.subarray(0, count * 3);
  const colors = values.subarray(count * 3, count * 6);
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geometry.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  geometry.computeBoundingSphere();
  const material = new THREE.PointsMaterial({
    size: Math.max(meta.size || 0.01, 0.001),
    map: sprite,
    vertexColors: true,
    transparent: true,
    opacity: 0.96,
    alphaTest: 0.03,
    depthWrite: false,
    sizeAttenuation: true,
  });
  const points = new THREE.Points(geometry, material);
  disposePoints();
  state.points = points;
  state.meta = meta;
  scene.add(points);
  if (!state.initial) fitCamera(meta);
  $('sourceInfo').textContent = `${meta.count.toLocaleString()} Gaussians`;
}

function setImage(id, url) {
  const image = $(id);
  if (url) image.src = `${url}?v=${Date.now()}`;
  else image.removeAttribute('src');
}

function applyState(data, { resetCamera = false } = {}) {
  state.session = data;
  if (resetCamera) {
    state.initial = data.initial_camera;
    if (data.initial_camera) setCameraFromView(data.initial_camera);
  }
  setImage('renderImg', data.render_url);
  setImage('guideImg', data.guide_url);
  setImage('previewImg', data.preview_url);
  $('report').innerHTML = data.added
    ? `<strong>+${data.added.toLocaleString()}</strong> Gaussians added. ${data.count.toLocaleString()} total.`
    : '';
  $('sourceInfo').textContent = `${data.count.toLocaleString()} Gaussians`;
  if (resetCamera) {
    loadPoints(`${data.points_url}?v=${Date.now()}`, data.points_bin).catch((error) => {
      setStatus(error.message, 'bad');
    });
  }
  updateButtons();
}

async function loadSession(data, { resetCamera = true } = {}) {
  applyState(data, { resetCamera });
  if (!resetCamera) {
    await loadPoints(`${data.points_url}?v=${Date.now()}`, data.points_bin);
    applyState(data);
  }
  setStatus(`Loaded ${data.count.toLocaleString()} Gaussians. Orbit, then render.`, 'good');
}

async function uploadSplat(event) {
  const file = event.target.files?.[0];
  if (!file) return;
  try {
    setBusy(true, 'Uploading splat…');
    const form = new FormData();
    form.append('file', file);
    const data = await api('/api/upload/splat', { method: 'POST', body: form });
    state.initial = null;
    await loadSession(data, { resetCamera: true });
  } catch (error) {
    setStatus(error.message, 'bad');
  } finally {
    setBusy(false);
  }
}

async function uploadImage(event) {
  const file = event.target.files?.[0];
  if (!file) return;
  try {
    setBusy(true, 'Generating 3D from the image with local IDOL. This can take a minute…');
    const form = new FormData();
    form.append('file', file);
    const data = await api('/api/upload/image', { method: 'POST', body: form });
    state.initial = null;
    await loadSession(data, { resetCamera: true });
  } catch (error) {
    setStatus(error.message, 'bad');
  } finally {
    setBusy(false);
  }
}

async function renderView() {
  if (!state.session) return;
  try {
    setBusy(true, 'Rendering the current camera…');
    controls.update();
    camera.updateMatrixWorld(true);
    const view = camera.matrixWorldInverse.clone();
    const projection = camera.projectionMatrix.clone();
    const data = await api(`/api/session/${state.session.session}/render`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ view: view.elements, projection: projection.elements, width: 512, height: 512 }),
    });
    applyState(data);
    setStatus('Rendered. Edit this image, then apply it in 3D.', 'good');
  } catch (error) {
    setStatus(error.message, 'bad');
  } finally {
    setBusy(false);
  }
}

async function runFlux() {
  if (!state.session?.render_url) return;
  const prompt = $('prompt').value.trim();
  if (!prompt) { setStatus('Enter an edit prompt.', 'bad'); return; }
  const steps = Math.max(1, Math.min(50, Number($('steps').value) || 10));
  try {
    setBusy(true, 'Running FLUX locally. The first run may download about 16 GB…');
    const data = await api(`/api/session/${state.session.session}/flux`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ prompt, steps, seed: 7 }),
    });
    applyState(data);
    setStatus('Edited image ready. Apply it to the splat.', 'good');
  } catch (error) {
    setStatus(error.message, 'bad');
  } finally {
    setBusy(false);
  }
}

async function applyEdit() {
  if (!state.session?.guide_url) return;
  try {
    setBusy(true, 'Applying the image edit to the splat…');
    const data = await api(`/api/session/${state.session.session}/apply`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ threshold: 0.5, mask_threshold: 0.15, dilation: 2, largest_component: true }),
    });
    await loadSession(data, { resetCamera: false });
    setStatus(`Added ${data.added.toLocaleString()} Gaussians. Orbit the result.`, 'good');
  } catch (error) {
    setStatus(error.message, 'bad');
  } finally {
    setBusy(false);
  }
}

async function resetEdit() {
  if (!state.session) return;
  try {
    setBusy(true, 'Resetting to the source splat…');
    const data = await api(`/api/session/${state.session.session}/reset`, { method: 'POST' });
    await loadSession(data, { resetCamera: false });
    setStatus('Reset to the source splat.', 'good');
  } catch (error) {
    setStatus(error.message, 'bad');
  } finally {
    setBusy(false);
  }
}

async function loadDemo() {
  try {
    setBusy(true, 'Loading the example splat and edit�');
    const data = await api('/api/demo', { method: 'POST' });
    state.initial = null;
    await loadSession(data, { resetCamera: true });
    setStatus('Example loaded. Orbit the splat, then try Apply edit to splat.', 'good');
  } catch (error) {
    setStatus(error.message, 'bad');
  } finally {
    setBusy(false);
  }
}

$('demoBtn').addEventListener('click', loadDemo);
$('splatFile').addEventListener('change', uploadSplat);
$('imageFile').addEventListener('change', uploadImage);
$('renderBtn').addEventListener('click', renderView);
$('fluxBtn').addEventListener('click', runFlux);
$('applyBtn').addEventListener('click', applyEdit);
$('resetBtn').addEventListener('click', resetEdit);
$('fitBtn').addEventListener('click', () => {
  if (state.session?.default_camera) {
    setCameraFromView(state.session.default_camera);
  } else if (state.meta) {
    fitCamera(state.meta);
  }
});
$('downloadBtn').addEventListener('click', () => {
  if (state.session?.edited_url) window.location.href = state.session.edited_url;
});

function animate() {
  controls.update();
  renderer.render(scene, camera);
}
renderer.setAnimationLoop(animate);

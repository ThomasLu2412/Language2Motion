import { createViewer } from './viewer.js';

const byId = id => document.getElementById(id);
const viewport = byId('viewport');
const timeline = byId('timeline');
const play = byId('play');
const originalButton = byId('original');
const editedButton = byId('edited');
const historySelect = byId('version-history');
const reset = byId('reset');
const instruction = byId('instruction');
const apply = byId('apply');
const status = byId('status');
const cropExample = byId('example-crop');
const speedExample = byId('example-speed');
const replaceExample = byId('example-replace');
const neuralExample = byId('example-neural');
const selectionStart = byId('selection-start');
const selectionEnd = byId('selection-end');
const preview = globalThis.language2motionPreview;
const library = byId('motion-library');
const libraryButton = byId('sample');
const search = byId('motion-search');
const category = byId('motion-category');
const results = byId('motion-results');
const librarySummary = byId('library-summary');
const boundaryMode = byId('boundary-mode');
let history = [];
let catalog;
let sourceName;
let loadingTrack = false;
let submitting = false;
let backgroundResult;

let viewer;
let original;
let edited;
let current;
let navigationCount = 0;
let playhead = 0;
let anchorTime = 0;
let anchorClock = 0;
let request;
let replacementExample;
let neuralInstruction;
let selectionEpoch;

function clearSelection() {
  selectionStart.value = '';
  selectionEnd.value = '';
}

function activeSelection() {
  if (!selectionEpoch || (!selectionStart.value && !selectionEnd.value)) return undefined;
  return {
    version: current.id,
    epoch: selectionEpoch,
    start_s: selectionStart.value === '' ? null : selectionStart.valueAsNumber,
    end_s: selectionEnd.value === '' ? null : selectionEnd.valueAsNumber,
  };
}

function showStatus(message, state) {
  status.textContent = message;
  status.dataset.state = state;
  status.hidden = !message;
}

function showFrame(time) {
  playhead = Math.min(time, current.duration_s);
  timeline.value = playhead;
  byId('time').textContent = playhead.toFixed(2) + ' / ' + current.duration_s.toFixed(2) + ' s';
  viewer.draw(playhead);
}

function playFrame(now) {
  showFrame((anchorTime + (now - anchorClock) / 1000) % current.duration_s);
  request = requestAnimationFrame(playFrame);
}

function setPlaying(active) {
  if (request !== undefined) cancelAnimationFrame(request);
  request = undefined;
  play.dataset.playing = active;
  play.setAttribute('aria-label', active ? 'Pause' : 'Play');
  if (active) {
    anchorTime = playhead >= current.duration_s ? 0 : playhead;
    anchorClock = performance.now();
    request = requestAnimationFrame(playFrame);
  }
}

function useTrack(track, autoplay = false, time = 0, fitTrack = false) {
  const changedSource = current?.motion_id !== track.motion_id;
  if (changedSource || current?.id !== track.id) clearSelection();
  current = track;
  selectionStart.max = track.duration_s;
  selectionEnd.max = track.duration_s;
  timeline.max = track.duration_s;
  timeline.step = Math.min(0.001, track.duration_s);
  timeline.disabled = false;
  originalButton.setAttribute('aria-pressed', track.id === 'original');
  editedButton.setAttribute('aria-pressed', track.id === edited?.id);
  historySelect.value = track.id;
  const fps = Number(track.fps.toFixed(2));
  byId('track-info').textContent = track.label + ' · ' + track.qpos.length + ' frames · ' + fps + ' Hz';
  byId('editing-base').textContent = 'Editing: ' + versionName(track) + basedOn(track);
  viewer.setTrack(track, changedSource || fitTrack);
  showFrame(time);
  setPlaying(autoplay);
}

function versionName(track) {
  if (track.id === 'original') return 'Original';
  return `Version ${track.number ?? 1} · ${track.label}`;
}

function basedOn(track) {
  if (track.id === 'original') return '';
  return track.parent_number ? `  ·  Based on Version ${track.parent_number}` : '  ·  Based on Original';
}

function updateHistory(versions) {
  history = versions;
  edited = versions.at(-1)?.id === 'original' ? undefined : versions.at(-1);
  historySelect.replaceChildren(...versions.map(version =>
    new Option(versionName(version) + basedOn(version), version.id)));
  historySelect.hidden = versions.length < 2;
  historySelect.value = current?.id ?? 'original';
  editedButton.disabled = !edited;
  editedButton.setAttribute('aria-pressed', Boolean(edited && edited.id === current?.id));
}

function includeVersion(versions, track) {
  if (versions.some(version => version.id === track.id)) return versions;
  const next = [...versions, track];
  if (next.length > 25) next.splice(1, 1);
  return next;
}

function syncApply() {
  apply.disabled = submitting || loadingTrack;
}

function trackUrl(motion, version) {
  return './api/track?' + new URLSearchParams({ motion, version });
}

async function navigate(motion, version, displayName) {
  if (!current || loadingTrack || (current.motion_id === motion && current.id === version)) return;
  navigationCount++;
  loadingTrack = true;
  syncApply();
  try {
    const completionAtLoad = backgroundResult;
    const payload = await jsonResponse(trackUrl(motion, version));
    const changedSource = motion !== current.motion_id;
    if (changedSource) {
      original = payload.track;
      sourceName = displayName;
      libraryButton.textContent = sourceName + ' ▾';
    }
    selectionEpoch = payload.selection_epoch;
    const versions = backgroundResult !== completionAtLoad && backgroundResult?.motion_id === motion
      ? includeVersion(payload.history, backgroundResult) : payload.history;
    updateHistory(versions);
    useTrack(payload.track, changedSource || request !== undefined, changedSource ? 0 : playhead);
    if (changedSource) {
      showPlan();
      if (!backgroundResult) showStatus(submitting ? 'Finishing the edit on the previous source…' : '', '');
    }
    library.close();
  } catch (error) {
    historySelect.value = current.id;
    showStatus(error.message, 'attention');
  } finally {
    loadingTrack = false;
    syncApply();
  }
}

function renderLibrary() {
  const term = search.value.toLowerCase().trim();
  const rows = catalog.filter(m => (!category.value || m.category === category.value) &&
    (!term || (m.name + ' ' + m.motion_id).toLowerCase().includes(term)));
  librarySummary.textContent = `${rows.length} of ${catalog.length} motions`;
  results.replaceChildren(...rows.map(m => {
    const row = document.createElement('li');
    const button = document.createElement('button');
    button.type = 'button';
    button.dataset.motion = m.motion_id;
    if (m.motion_id === current.motion_id) button.setAttribute('aria-current', 'true');
    const info = document.createElement('span');
    button.textContent = m.name;
    if (m.thumbnail) {
      const img = document.createElement('img');
      img.src = m.thumbnail;
      img.loading = 'lazy';
      img.alt = '';
      button.prepend(img);
    }
    info.textContent = `${m.category} · ${m.duration_s.toFixed(2)} s · ${m.frames} frames`;
    button.append(info);
    button.addEventListener('click', () => {
      if (m.motion_id === current.motion_id) library.close();
      else navigate(m.motion_id, 'original', m.name);
    });
    row.append(button);
    return row;
  }));
}

libraryButton.addEventListener('click', async () => {
  if (!library.open) library.showModal();
  if (!catalog) {
    librarySummary.textContent = 'Loading motion catalog…';
    try {
      catalog = (await jsonResponse('./api/library')).motions;
      const categories = [...new Set(catalog.map(row => row.category))].sort();
      category.append(...categories.map(name => new Option(name, name)));
    } catch (error) {
      librarySummary.textContent = error.message;
      return;
    }
  }
  renderLibrary();
  search.focus();
});
byId('library-close').addEventListener('click', () => library.close());
search.addEventListener('input', () => { if (catalog) renderLibrary(); });
category.addEventListener('change', () => { if (catalog) renderLibrary(); });

async function jsonResponse(url, options) {
  const signal = AbortSignal.timeout?.(20000);
  const response = await (preview?.request ?? fetch)(url, { ...options, signal });
  const result = await response.json().catch(() => {
    throw new Error(`The server returned an unreadable response (HTTP ${response.status}).`);
  });
  if (!response.ok) throw new Error(result.message || 'The server could not complete the request.');
  return result;
}

play.addEventListener('click', () => setPlaying(request === undefined));
timeline.addEventListener('input', () => {
  showFrame(Number(timeline.value));
  if (request !== undefined) setPlaying(true);
});
originalButton.addEventListener('click', () => navigate(current.motion_id, 'original', sourceName));
editedButton.addEventListener('click', () => navigate(current.motion_id, edited.id, sourceName));
historySelect.addEventListener('change', () => navigate(current.motion_id, historySelect.value, sourceName));
reset.addEventListener('click', () => viewer.resetView());
byId('clear-selection').addEventListener('click', clearSelection);
byId('selection-start-here').addEventListener('click', () => {
  selectionStart.value = Math.min(Number(playhead.toFixed(3)), current.duration_s);
});
byId('selection-end-here').addEventListener('click', () => {
  selectionEnd.value = Math.min(Number(playhead.toFixed(3)), current.duration_s);
});

cropExample.addEventListener('click', () => {
  instruction.value = current.duration_s >= 3
    ? 'Crop from 1.4 to 3 seconds'
    : 'Crop from 0 to ' + (current.duration_s / 2).toPrecision(3) + ' seconds';
  instruction.focus();
});
speedExample.addEventListener('click', () => {
  instruction.value = current.duration_s >= 4
    ? 'Slow down by 20% from 2 to 4 seconds'
    : 'Slow this clip down by 20%';
  instruction.focus();
});
replaceExample.addEventListener('click', async () => {
  await navigate(current.motion_id, 'original', sourceName);
  instruction.value = replacementExample;
  instruction.focus();
});
neuralExample.addEventListener('click', async () => {
  await navigate(current.motion_id, 'original', sourceName);
  instruction.value = neuralInstruction;
  instruction.focus();
});

function showPlan(result) {
  const display = byId('edit-plan');
  const decision = result?.decision;
  const plan = decision?.plan ?? result?.stats?.nlp;
  display.hidden = !plan;
  if (!plan) return;
  const route = decision?.route === 'neural' || result?.stats?.nlp ? 'Neural' : 'Rule';
  const { start_s, end_s } = plan.scope;
  const detail = plan.parameters?.prompt ?? (
    plan.parameters?.speed_factor !== undefined ? `${plan.parameters.speed_factor.toPrecision(4)}×` : ''
  );
  const edges = decision?.boundary;
  const boundary = edges ? `Start ${edges.start}, end ${edges.end} · sampled ${edges.sample_times_s.map(x => x.toFixed(3)).join('–')} s` : '';
  const implicit = decision?.scope_origin === 'default_last_three_seconds' ? 'Default ending interval' : '';
  const state = decision?.stages?.validated === false ? 'Plan rejected' : 'Edit plan';
  display.textContent = [
    `${state} · ${route} · ${plan.operation} ${start_s}–${end_s} s`,
    detail, boundary, implicit, plan.preserve_outside ? 'Keep surrounding motion' : '',
  ].filter(Boolean).join(' · ');
}

byId('edit-form').addEventListener('submit', async event => {
  event.preventDefault();
  const text = instruction.value.trim();
  if (!current || !text || apply.disabled) return;
  submitting = true;
  backgroundResult = undefined;
  syncApply();
  apply.textContent = 'Applying…';
  showPlan();
  showStatus('Checking the edit…', '');
  const submittedNavigation = navigationCount;
  const submittedMotion = current.motion_id;
  const submittedName = sourceName;
  const started = performance.now();
  try {
    let result = await jsonResponse('./api/edit', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ instruction: text, motion: submittedMotion, version: current.id,
        selection: activeSelection(), boundary_mode: boundaryMode.value }),
    });
    const generating = result.status === 'pending';
    if (generating) {
      apply.textContent = 'Generating…';
      if (current.motion_id === submittedMotion) showPlan(result);
      showStatus('Generating with Kimodo…', '');
    }
    while (result.status === 'pending') {
      if (performance.now() - started > 11 * 60 * 1000) {
        throw new Error('The replacement is taking too long. Return to the original and try again.');
      }
      await new Promise(resolve => setTimeout(resolve, 700));
      result = await jsonResponse('./api/jobs/' + result.job);
    }
    if (current.motion_id === submittedMotion) showPlan(result);
    if (result.status !== 'completed') {
      const hint = ['unsupported', 'needs_clarification', 'invalid_edit'].includes(result.status)
        ? ' Try a single edit with explicit times and parameters.' : '';
      showStatus((result.message || 'The edit could not be completed.') + hint, 'attention');
      return;
    }
    const track = result.track;
    const keepCurrent = submittedNavigation !== navigationCount || loadingTrack;
    if (current.motion_id === submittedMotion) {
      updateHistory(includeVersion(history, track));
    }
    if (keepCurrent) {
      backgroundResult = track;
      showStatus(`Edit complete · ${submittedName} · ${versionName(track)}. Find it in that motion’s history.`, 'success');
      return;
    }
    useTrack(track, true, 0, generating);
    const message = result.note || (
      result.elapsed_ms < 1000
        ? 'Edit applied · ' + result.elapsed_ms + ' ms processing'
        : 'Edit applied · ' + (result.elapsed_ms / 1000).toFixed(1) + ' s processing'
    );
    showStatus(message, 'success');
  } catch (error) {
    showStatus(error.name === 'TimeoutError' ? 'The server did not respond in time.' : error.message, 'attention');
  } finally {
    submitting = false;
    syncApply();
    apply.textContent = 'Apply edit';
  }
});

async function start() {
  try {
    const workspace = await jsonResponse('./api/workspace');
    original = workspace.track;
    replacementExample = workspace.replacement_example;
    neuralInstruction = workspace.neural_example;
    selectionEpoch = workspace.selection_epoch;
    byId('selection').hidden = !selectionEpoch;
    sourceName = workspace.sample;
    libraryButton.textContent = sourceName + (workspace.catalog_enabled ? ' ▾' : '');
    libraryButton.disabled = !workspace.catalog_enabled;
    viewer = await createViewer(viewport, workspace.robot, original, preview?.loadGeometry);
    for (const control of [play, originalButton, reset, instruction, apply, cropExample, speedExample]) {
      control.disabled = false;
    }
    replaceExample.disabled = !replacementExample;
    neuralExample.hidden = !neuralInstruction;
    neuralExample.disabled = !neuralInstruction;
    byId('offline-note').hidden = !preview || !replacementExample;
    updateHistory(workspace.history ?? [original]);
    useTrack(original, !matchMedia('(prefers-reduced-motion: reduce)').matches);
  } catch (error) {
    byId('sample').textContent = 'Preview unavailable';
    const message = 'Could not start the 3D preview. ' + error.message;
    const loading = byId('loading');
    if (loading) loading.textContent = message;
    showStatus(message, 'attention');
  }
}

start();

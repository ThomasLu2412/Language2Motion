import { createViewer } from './viewer.js';

const byId = id => document.getElementById(id);
const originalButton = byId('original');
const editedButton = byId('edited');
const play = byId('play');
const timeline = byId('timeline');
const instruction = byId('instruction');
const status = byId('status');

const instructions = [
  /^sit(?: down)? on (?<target>.+?) instead of (?<source>.+)$/,
  /^switch from (?<source>.+?) to (?<target>.+)$/,
  /^walk to (?<target>.+?) and sit down$/,
  /^sit(?: down)? on (?<target>.+)$/,
  /^change (?:the )?sitting target to (?<target>.+)$/,
  /^return to (?<target>.+)$/,
];

function chair(reference) {
  const name = reference.trim().replace(/^the /, '');
  if (/^(?:chair )?a$|^teal(?: chair)?$/.test(name)) return 'A';
  if (/^(?:chair )?b$|^orange(?: chair)?$/.test(name)) return 'B';
  if (/\b(?:and|or)\b|[/,]/.test(name)) {
    throw new Error('Choose one target chair, either Chair A or Chair B.');
  }
  throw new Error('That chair is unavailable. Choose Chair A (teal) or Chair B (orange).');
}

function parseInstruction(text, currentChair) {
  const clean = text.toLowerCase().trim().replace(/\s+/g, ' ').replace(/[.!?]+$/, '');
  for (const pattern of instructions) {
    const match = clean.match(pattern);
    if (!match) continue;
    const target = chair(match.groups.target);
    const source = match.groups.source ? chair(match.groups.source) : currentChair;
    if (match.groups.source && source === target) {
      throw new Error('Choose different source and target chairs.');
    }
    return { source, target };
  }
  throw new Error('Try an instruction such as “Walk to chair B and sit down.”');
}

function showStatus(message, state) {
  status.textContent = message;
  status.dataset.state = state;
  status.hidden = !message;
}

function showPlan(plan) {
  const fields = [
    ['Operation', plan.operation],
    ['Source', 'Chair ' + plan.source],
    ['Target', 'Chair ' + plan.target],
    ['Displacement', plan.displacement_m.toFixed(2) + ' m'],
    ['Method', plan.method],
    ['Execution', plan.execution],
  ];
  byId('plan-fields').replaceChildren(...fields.flatMap(([name, value]) => {
    const term = document.createElement('dt');
    const detail = document.createElement('dd');
    term.textContent = name;
    detail.textContent = value;
    return [term, detail];
  }));
  byId('edit-plan').hidden = false;
}

async function read(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error('The scene or trajectory is unavailable. Reload the page to retry.');
  return response.json();
}

async function start() {
  const [workspace, scene] = await Promise.all([read('./api/workspace'), read('./api/chair-prototype')]);
  const tracks = {
    A: scene.tracks.find(track => track.id === 'original_A'),
    B: scene.tracks.find(track => track.id === 'connector_and_sit_B'),
  };
  const seats = {
    A: scene.boxes.find(box => box.chair === 'A' && box.part === 'seat'),
    B: scene.boxes.find(box => box.chair === 'B' && box.part === 'seat'),
  };
  if (!tracks.A || !tracks.B || !seats.A || !seats.B) {
    throw new Error('The two-chair scene is incomplete.');
  }
  const displacement = Math.hypot(...seats.B.position.map((value, index) => value - seats.A.position[index]));
  const viewer = await createViewer(byId('viewport'), workspace.robot, tracks.A);
  viewer.addChairGeometry(scene.boxes);

  let displayed = 'A';
  let edited;
  let track = tracks.A;
  let playhead = 0;
  let playing = false;
  let request;
  let anchorTime;
  let anchorClock;

  function draw(time) {
    playhead = Math.min(time, track.duration_s);
    timeline.value = playhead;
    byId('time').textContent = `${playhead.toFixed(2)} / ${track.duration_s.toFixed(2)} s`;
    viewer.draw(playhead);
  }

  function playFrame(now) {
    draw((anchorTime + (now - anchorClock) / 1000) % track.duration_s);
    request = requestAnimationFrame(playFrame);
  }

  function setPlaying(value) {
    cancelAnimationFrame(request);
    playing = value;
    play.dataset.playing = value;
    play.setAttribute('aria-label', value ? 'Pause' : 'Play');
    if (value) {
      anchorTime = playhead >= track.duration_s ? 0 : playhead;
      anchorClock = performance.now();
      request = requestAnimationFrame(playFrame);
    }
  }

  function useTrack(chairId, isEdited, autoplay, time = 0) {
    displayed = chairId;
    track = tracks[chairId];
    originalButton.setAttribute('aria-pressed', !isEdited);
    editedButton.setAttribute('aria-pressed', isEdited);
    timeline.max = track.duration_s;
    byId('editing-base').textContent = 'Viewing Chair ' + chairId;
    byId('track-info').textContent = `Chair ${chairId} · ${track.qpos.length} frames · ${track.fps} Hz`;
    viewer.setTrack(track);
    draw(time);
    setPlaying(autoplay);
  }

  play.addEventListener('click', () => setPlaying(!playing));
  timeline.addEventListener('input', () => {
    draw(timeline.valueAsNumber);
    if (playing) setPlaying(true);
  });
  byId('reset').addEventListener('click', viewer.resetView);
  originalButton.addEventListener('click', () => useTrack('A', false, playing, playhead));
  editedButton.addEventListener('click', () => useTrack(edited, true, playing, playhead));
  for (const [id, text] of [
    ['example-b', 'Sit on chair B instead of chair A.'],
    ['example-a', 'Return to chair A.'],
  ]) {
    byId(id).addEventListener('click', () => {
      instruction.value = text;
      instruction.focus();
    });
  }

  byId('edit-form').addEventListener('submit', event => {
    event.preventDefault();
    try {
      const { source, target } = parseInstruction(instruction.value, displayed);
      const plan = {
        operation: 'Scene retargeting',
        source,
        target,
        displacement_m: source === target ? 0 : displacement,
        method: target === 'B' ? 'Connection + seated motion' : 'Original reference',
        execution: 'Precomputed trajectory',
      };
      edited = target;
      editedButton.disabled = false;
      useTrack(edited, true, true);
      showPlan(plan);
      showStatus(`Chair ${target} loaded.`, 'success');
    } catch (error) {
      showStatus(error.message + ' The current motion is unchanged.', 'attention');
    }
  });

  useTrack('A', false, true);
  for (const control of [originalButton, play, timeline, instruction, byId('reset'), byId('apply'),
                         byId('example-a'), byId('example-b')]) control.disabled = false;
}

start().catch(error => {
  const loading = byId('loading');
  if (loading) loading.textContent = 'Could not load the chair scene.';
  showStatus(error.message, 'attention');
});

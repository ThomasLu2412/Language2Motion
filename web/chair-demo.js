import { createViewer } from './viewer.js';

const status = document.getElementById('chair-status');
const select = document.getElementById('chair-track');
const play = document.getElementById('chair-play');

async function read(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error('Chair experiment output is unavailable.');
  return response.json();
}

try {
  const [workspace, prototype] = await Promise.all([read('./api/workspace'), read('./api/chair-prototype')]);
  const tracks = new Map(prototype.tracks.map(track => [track.id, track]));
  let track = tracks.get('original_A');
  const viewer = await createViewer(document.getElementById('viewport'), workspace.robot, track);
  viewer.addChairGeometry(prototype.boxes);
  let running = false;
  let start;
  let request;
  function draw(now) {
    const seconds = ((now - start) / 1000) % track.duration_s;
    viewer.draw(seconds);
    request = requestAnimationFrame(draw);
  }
  function pause() {
    running = false;
    cancelAnimationFrame(request);
    play.textContent = 'Play';
  }
  select.addEventListener('change', () => {
    pause();
    track = tracks.get(select.value);
    viewer.setTrack(track);
    const summary = {
      original_A: 'Reference · Chair A',
      end_anchor_B: 'Trial reached Chair B with visible seat penetration during the approach.',
      connector_and_sit_B: 'Preferred trial · Fixed Chair B target and reduced penetration.',
    };
    status.textContent = summary[track.id];
  });
  play.addEventListener('click', () => {
    if (running) {
      pause();
      return;
    }
    running = true;
    start = performance.now();
    play.textContent = 'Pause';
    request = requestAnimationFrame(draw);
  });
  status.textContent = 'Chair A and Chair B stay fixed during playback.';
  select.disabled = play.disabled = false;
} catch (error) {
  status.textContent = error.message;
}

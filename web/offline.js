import { Quaternion } from 'three';

// Direct edits run locally. Motion generation uses the bundled model result.
const workspace = JSON.parse(document.getElementById('preview-data').textContent);
const meshes = JSON.parse(document.getElementById('preview-meshes').textContent);
const versions = new Map([['original', workspace.track]]);
let nextVersion = 1;

const number = '(?:[0-9]+(?:\\.[0-9]+)?|\\.[0-9]+)';
const crop = new RegExp(
  "^crop (?:from )?(" + number + ")(?:\\s*s(?:econds?)?)?\\s*(?:to|–|-)\\s*(" +
  number + ")\\s*(?:seconds?|s)$",
);
const speed = new RegExp("^slow this clip down by (" + number + ")\\s*%$");
const faster = new RegExp("^speed this clip up by (" + number + ")\\s*%$");
const multiplier = new RegExp("^set playback speed to (" + number + ")\\s*[x×]$");
const localSpeed = new RegExp(
  "^(slow down|speed up) by (" + number + ")\\s*(?:%|percent) from (" + number +
  ") to (" + number + ")\\s*(?:seconds?|s)$",
);

function retime(source, start, end, factor) {
  if (!(0 <= start && start < end && end <= source.duration_s) || factor <= 0) {
    throw new Error('Choose a time range inside the clip and a positive playback speed.');
  }
  const fps = source.fps;
  const poses = source.qpos;
  if (start === 0 && end === source.duration_s) {
    return { qpos: poses, fps: fps * factor };
  }
  const left = Math.min(poses.length - 1, Math.round(start * fps));
  const right = Math.min(poses.length - 1, Math.round(end * fps));
  const old = right - left;
  if (old <= 0) throw new Error('Choose a range bounded by different source poses.');
  if (old / factor > 20000) throw new Error('This edit would create more than 20,000 preview frames.');
  const count = Math.max(1, Math.round(old / factor));
  if (count === old) return { qpos: poses, fps };

  const ramp = Math.min(count / 4, old / 4, fps / 4);
  const pace = (old - ramp) / (count - ramp);
  const first = new Quaternion();
  const second = new Quaternion();
  const middle = [poses[left]];
  for (let i = 1; i < count; i++) {
    const half = Math.min(i, count - i);
    const mapped = pace * half + (1 - pace) * (half < ramp
      ? half / 2 + ramp / (2 * Math.PI) * Math.sin(Math.PI * half / ramp)
      : ramp / 2);
    const sample = Math.max(0, Math.min(old, i <= count / 2 ? mapped : old - mapped));
    const index = left + Math.floor(sample);
    const alpha = sample - Math.floor(sample);
    const a = poses[index];
    const b = poses[Math.min(right, index + 1)];
    const q = a.map((value, column) => value + (b[column] - value) * alpha);
    first.set(a[4], a[5], a[6], a[3]).normalize();
    second.set(b[4], b[5], b[6], b[3]).normalize();
    first.slerp(second, alpha);
    q.splice(3, 4, first.w, first.x, first.y, first.z);
    middle.push(q);
  }
  middle.push(poses[right]);
  return { qpos: poses.slice(0, left).concat(middle, poses.slice(right + 1)), fps };
}

function normalize(text) {
  return text.normalize('NFKC').toLowerCase().trim().replace(/\s+/g, ' ').replace(/\.$/, '');
}

function respond(result) {
  return new Response(JSON.stringify(result), { headers: { 'Content-Type': 'application/json' } });
}

async function request(url, options) {
  if (url === './api/workspace') return respond(workspace);
  const started = performance.now();
  const { instruction, version } = JSON.parse(options.body);
  const source = versions.get(version);
  const text = normalize(instruction);
  const interval = crop.exec(text);
  const slow = speed.exec(text);
  const quick = faster.exec(text);
  const fixed = multiplier.exec(text);
  const local = localSpeed.exec(text);
  let { qpos, fps } = source;
  let label;
  let note;
  if (text.startsWith('replace')) {
    if (!workspace.replacement_track || version !== 'original'
        || text !== normalize(workspace.replacement_example)) {
      return respond({ message: 'Use Replace a segment for the bundled example, or the local server to generate a new one.' });
    }
    ({ qpos, fps, label } = workspace.replacement_track);
    note = 'Loaded the bundled Kimodo result · both boundaries preserved.';
  } else if (interval) {
    const start = Number(interval[1]);
    const end = Number(interval[2]);
    if (!(0 <= start && start < end && end <= source.duration_s)) {
      return respond({ message: 'Choose a range within 0–' + source.duration_s.toFixed(2) + ' s.' });
    }
    qpos = qpos.filter((_, index) => index / fps >= start && index / fps < end);
    if (!qpos.length) return respond({ message: 'That range contains no sampled frames.' });
    label = 'Crop';
  } else if (local) {
    const start = Number(local[3]);
    const end = Number(local[4]);
    const direction = local[1] === 'slow down' ? -1 : 1;
    const factor = 1 + direction * Number(local[2]) / 100;
    try {
      ({ qpos, fps } = retime(source, start, end, factor));
    } catch (error) {
      return respond({ message: error.message });
    }
    label = Number(factor.toPrecision(6)) + '× on ' + start + '–' + end + ' s';
  } else if (slow || quick || fixed) {
    const factor = slow ? 1 - Number(slow[1]) / 100
      : quick ? 1 + Number(quick[1]) / 100 : Number(fixed[1]);
    if (!Number.isFinite(fps * factor) || fps * factor <= 0 || !Number.isFinite(qpos.length / (fps * factor))) {
      return respond({ message: 'Choose a finite positive playback speed.' });
    }
    fps *= factor;
    label = Number(factor.toPrecision(6)) + '× speed';
  } else {
    const message = text === 'crop' ? 'Which part of the motion should change?'
      : 'Use the example buttons for the supported offline edits.';
    return respond({ message });
  }
  const track = { id: String(nextVersion++), label, fps, duration_s: qpos.length / fps, qpos };
  versions.set(track.id, track);
  return respond({
    status: 'completed', track, note,
    elapsed_ms: Math.round((performance.now() - started) * 10) / 10,
  });
}

async function loadGeometry(loader, file) {
  const raw = Uint8Array.from(atob(meshes[file]), letter => letter.charCodeAt(0));
  const stream = new Blob([raw]).stream().pipeThrough(new DecompressionStream('gzip'));
  return loader.parse(await new Response(stream).arrayBuffer());
}

globalThis.language2motionPreview = { request, loadGeometry };

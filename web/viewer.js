import * as THREE from 'three';
import { OrbitControls } from './vendor/OrbitControls.js';
import { STLLoader } from './vendor/STLLoader.js';

export async function createViewer(
  container, robot, original,
  loadGeometry = (loader, file) => loader.loadAsync('./robot/' + encodeURIComponent(file)),
) {
  const loader = new STLLoader();
  const filenames = new Set(robot.parts.flatMap(part => part.meshes.map(mesh => mesh.file)));
  const geometry = new Map(await Promise.all([...filenames].map(async file => [
    file, await loadGeometry(loader, file),
  ])));

  const scene = new THREE.Scene();
  scene.background = new THREE.Color('#121b28');
  scene.fog = new THREE.FogExp2('#121b28', 0.044);
  const camera = new THREE.PerspectiveCamera(34, 1, 0.025, 120);
  camera.up.set(0, 0, 1);
  const renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 1.75));
  renderer.domElement.setAttribute('aria-label', '3D Unitree G1 motion');
  container.replaceChildren(renderer.domElement);
  const controls = new OrbitControls(camera, renderer.domElement);
  const markers = [];
  const render = () => {
    renderer.render(scene, camera);
    for (const marker of markers) {
      const projected = marker.point.clone().project(camera);
      marker.label.hidden = projected.z < -1 || projected.z > 1;
      marker.label.style.transform = `translate(${(projected.x + 1) * container.clientWidth / 2}px,
        ${(1 - projected.y) * container.clientHeight / 2}px) translate(-50%, -100%)`;
    }
  };
  controls.addEventListener('change', render);

  scene.add(new THREE.HemisphereLight(0xe1f2ff, 0x657692, 1.8));
  const key = new THREE.DirectionalLight(0xfff2df, 2.1);
  key.position.set(3, -4, 6);
  scene.add(key);
  const fill = new THREE.DirectionalLight(0xa5d4ff, 1.1);
  fill.position.set(-2, 4, 2.5);
  scene.add(fill);

  // Bind poses, hinge axes and meshes come from the same G1 model as the NPZ pipeline.
  const bodies = new Map();
  const joints = [];
  let root;
  for (const part of robot.parts) {
    const bind = new THREE.Group();
    bind.position.fromArray(part.position);
    bind.quaternion.fromArray(part.quaternion).normalize();
    let body = bind;
    if (part.parent === 0) {
      root = bind;
      scene.add(bind);
    } else {
      bodies.get(part.parent).add(bind);
      if (part.joint) {
        const hinge = new THREE.Group();
        hinge.position.fromArray(part.joint.pivot);
        bind.add(hinge);
        body = new THREE.Group();
        body.position.copy(hinge.position).negate();
        hinge.add(body);
        joints.push({
          hinge,
          axis: new THREE.Vector3(...part.joint.axis).normalize(),
          index: part.joint.index,
          reference: part.joint.reference,
        });
      }
    }
    bodies.set(part.id, body);
    for (const visual of part.meshes) {
      const material = new THREE.MeshStandardMaterial({
        color: new THREE.Color().setRGB(...visual.color),
        roughness: 0.62,
        metalness: 0.14,
      });
      const mesh = new THREE.Mesh(geometry.get(visual.file), material);
      mesh.position.fromArray(visual.position);
      mesh.quaternion.fromArray(visual.quaternion).normalize();
      mesh.scale.fromArray(visual.scale);
      body.add(mesh);
    }
  }

  const bounds = new THREE.Box3().setFromPoints(original.qpos.map(
    pose => new THREE.Vector3(pose[0], pose[1], 0)
  ));
  const center = bounds.getCenter(new THREE.Vector3());
  const floor = new THREE.Mesh(
    new THREE.PlaneGeometry(60, 60),
    new THREE.MeshBasicMaterial({ color: '#182534' })
  );
  floor.position.set(center.x, center.y, -0.006);
  scene.add(floor);
  const grid = new THREE.GridHelper(36, 144, 0x4d6079, 0x334257);
  grid.rotation.x = Math.PI / 2;
  grid.position.set(center.x, center.y, 0);
  scene.add(grid);

  const path = new THREE.Line(
    new THREE.BufferGeometry(),
    new THREE.LineBasicMaterial({ color: 0x9ac56f, transparent: true, opacity: 0.66 }),
  );
  scene.add(path);

  const resetView = () => {
    controls.target.set(center.x, center.y, 0.66);
    const view = new THREE.Vector3(1, -0.42, 0.42).normalize();
    const right = new THREE.Vector3().crossVectors(camera.up, view).normalize();
    const up = new THREE.Vector3().crossVectors(view, right);
    const slopeY = Math.tan(THREE.MathUtils.degToRad(camera.fov / 2));
    const slopeX = slopeY * camera.aspect;
    let distance = 3.2;
    for (const x of [bounds.min.x - 0.3, bounds.max.x + 0.3]) {
      for (const y of [bounds.min.y - 0.3, bounds.max.y + 0.3]) {
        for (const z of [0, 1.55]) {
          const offset = new THREE.Vector3(x, y, z).sub(controls.target);
          const fit = Math.max(Math.abs(offset.dot(right)) / slopeX, Math.abs(offset.dot(up)) / slopeY);
          distance = Math.max(distance, offset.dot(view) + fit + 0.3);
        }
      }
    }
    camera.position.copy(controls.target).addScaledVector(
      view, distance,
    );
    controls.update();
    render();
  };

  const nextRotation = new THREE.Quaternion();
  let track;
  function draw(time) {
    const frames = track.qpos;
    const sample = Math.min(frames.length - 1, Math.max(0, time * track.fps));
    const index = Math.floor(sample);
    const alpha = sample - index;
    const pose = frames[index];
    const next = frames[Math.min(frames.length - 1, index + 1)];
    root.position.set(
      THREE.MathUtils.lerp(pose[0], next[0], alpha),
      THREE.MathUtils.lerp(pose[1], next[1], alpha),
      THREE.MathUtils.lerp(pose[2], next[2], alpha),
    );
    root.quaternion.set(pose[4], pose[5], pose[6], pose[3]).normalize();
    nextRotation.set(next[4], next[5], next[6], next[3]).normalize();
    root.quaternion.slerp(nextRotation, alpha);
    for (const joint of joints) {
      const angle = THREE.MathUtils.lerp(pose[joint.index], next[joint.index], alpha) - joint.reference;
      joint.hinge.quaternion.setFromAxisAngle(joint.axis, angle);
    }
    render();
  }

  function setTrack(nextTrack, fitSource = false) {
    track = nextTrack;
    path.geometry.dispose();
    path.geometry = new THREE.BufferGeometry().setFromPoints(track.qpos.map(
      pose => new THREE.Vector3(pose[0], pose[1], 0.013)
    ));
    if (fitSource) {
      bounds.setFromPoints(track.qpos.map(pose => new THREE.Vector3(pose[0], pose[1], 0)));
      bounds.getCenter(center);
      const scale = Math.max(1, bounds.getSize(new THREE.Vector3()).length() / 30);
      grid.position.set(center.x, center.y, 0);
      grid.scale.setScalar(scale);
      floor.position.set(center.x, center.y, -0.006);
      floor.scale.setScalar(scale);
      camera.far = Math.max(120, 120 * scale);
      camera.updateProjectionMatrix();
      resetView();
    }
    draw(0);
  }

  function resize() {
    renderer.setSize(container.clientWidth, container.clientHeight, false);
    camera.aspect = container.clientWidth / Math.max(1, container.clientHeight);
    camera.updateProjectionMatrix();
    render();
  }

  resize();
  resetView();
  setTrack(original);
  const observer = new ResizeObserver(resize);
  observer.observe(container);
  function addChairGeometry(boxes) {
    const materials = {
      A: new THREE.MeshStandardMaterial({color: '#267f7b'}),
      B: new THREE.MeshStandardMaterial({color: '#c97830'}),
    };
    for (const box of boxes) {
      const mesh = new THREE.Mesh(new THREE.BoxGeometry(...box.size), materials[box.chair]);
      mesh.position.fromArray(box.position);
      const [w, x, y, z] = box.quaternion;
      mesh.quaternion.set(x, y, z, w);
      scene.add(mesh);
      if (box.part === 'seat') {
        const label = document.createElement('span');
        label.className = 'scene-marker';
        label.textContent = 'Chair ' + box.chair;
        container.append(label);
        const point = new THREE.Vector3(...box.position);
        point.z += .34;
        markers.push({point, label});
      }
    }
    render();
  }

  return { draw, setTrack, resetView, addChairGeometry };
}

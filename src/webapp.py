"""Serve the local G1 motion viewer and English edit endpoint."""

import argparse
from collections import OrderedDict
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
import mimetypes
import os
from pathlib import Path
import shutil
import sys
from threading import Lock, Thread
from time import perf_counter
from typing import TYPE_CHECKING
from urllib.parse import parse_qs, urlsplit
from uuid import uuid4
import xml.etree.ElementTree as ET

import numpy as np

from edit_decision import PROFILES, Rejected, needs_selection, resolve_edit, selected_interval, validate_plan
from edit_contract_plus import frame_interval
from generation import DEFAULT_KIMODO, DEMO_INSTRUCTION, WORKSPACE, KimodoClient
from motion_ops import retime_interval
from motion_library import MotionCatalog
from boundary import resolve_boundary
from trajectory import G1_SCENE, G1Trajectory, load_reference

if TYPE_CHECKING:
    from hierarchical_nlp import NeuralParser
    from structured_nlp import StructuredParser


PROJECT = Path(__file__).resolve().parents[1]
DEFAULT_SONIC = Path(os.environ.get("SONIC_ROOT", WORKSPACE / "Projects/HMG_plus"))
DEFAULT_VIEWER = Path(os.environ.get("SCENE_VIEWER_ROOT", PROJECT / "assets/vendor"))
CHAIR_DEMO_DATA = Path(os.environ.get("L2M_CHAIR_DATA", PROJECT / "data/runtime/chair/web.json"))
SAMPLE = "walking_quip_360_R_002__A428"
NEURAL_EXAMPLE = "Give the opening three seconds 25% more time, and leave the rest as is."
MAX_EDITS = 24
MAX_RESIDENT_SOURCES = 8
LOGGER = logging.getLogger(__name__)
VENDOR_FILES = {
    "three.module.min.js", "three.core.min.js", "OrbitControls.js", "STLLoader.js",
    "LICENSE-three.txt",
}


@dataclass(frozen=True)
class Version:
    id: str
    label: str
    motion: G1Trajectory
    parent: str | None = None
    motion_id: str = "default"
    number: int = 0
    parent_number: int | None = None

    def metadata(self) -> dict:
        return {
            "id": self.id, "label": self.label, "motion_id": self.motion_id,
            "number": self.number, "parent": self.parent, "parent_number": self.parent_number,
            "fps": self.motion.fps, "frames": len(self.motion.qpos), "duration_s": self.motion.duration,
        }

    def preview(self) -> dict:
        return {**self.metadata(), "qpos": np.round(self.motion.qpos, 6).tolist()}


@dataclass
class History:
    original: Version
    epoch: str = field(default_factory=lambda: uuid4().hex)
    counter: int = 0
    versions: dict = field(init=False)

    def __post_init__(self):
        self.versions = {"original": self.original}


def xyzw(wxyz) -> list:
    return [*map(float, wxyz[1:]), float(wxyz[0])]


def robot_geometry(scene: Path) -> tuple[dict, dict[str, Path]]:
    import mujoco

    model = mujoco.MjModel.from_xml_path(str(scene))
    robot_path = scene.parent / "g1_29dof_old.xml"
    xml = ET.parse(robot_path).getroot()
    meshes = {mesh.attrib["name"]: mesh for mesh in xml.findall("asset/mesh")}
    files = {}
    parts = []
    for body in xml.iter("body"):
        body_id = model.body(body.attrib["name"]).id
        part = {
            "id": body_id,
            "parent": int(model.body_parentid[body_id]),
            "position": model.body_pos[body_id].tolist(),
            "quaternion": xyzw(model.body_quat[body_id]),
            "meshes": [],
        }
        if model.body_jntnum[body_id]:
            joint = model.body_jntadr[body_id]
            index = int(model.jnt_qposadr[joint])
            if index:
                part["joint"] = {
                    "index": index,
                    "axis": model.jnt_axis[joint].tolist(),
                    "pivot": model.jnt_pos[joint].tolist(),
                    "reference": float(model.qpos0[index]),
                }
        # The visual meshes in this model are in group 1.
        for geom in body.findall("geom[@group='1'][@type='mesh']"):
            mesh = meshes[geom.attrib["mesh"]]
            filename = mesh.attrib["file"]
            files[filename] = scene.parent / "meshes" / filename
            part["meshes"].append({
                "file": filename,
                "position": list(map(float, geom.get("pos", "0 0 0").split())),
                "quaternion": xyzw(list(map(float, geom.get("quat", "1 0 0 0").split()))),
                "scale": list(map(float, mesh.get("scale", "1 1 1").split())),
                "color": list(map(float, geom.get("rgba", "0.7 0.7 0.7 1").split()))[:3],
            })
        parts.append(part)

    joint_indices = {part["joint"]["index"] for part in parts if "joint" in part}
    if model.nq != 36 or joint_indices != set(range(7, model.nq)):
        raise ValueError("The browser rig requires the SONIC G1 29-joint scene.")
    return {"parts": parts}, files


class Workspace:
    def __init__(self, source: Path, scene: Path, vendor: Path, generator: KimodoClient | None = None,
                 neural: "NeuralParser | StructuredParser | None" = None, decision_profile: str = "E",
                 catalog: MotionCatalog | None = None):
        motion = load_reference(source, scene) if source.is_dir() else G1Trajectory.load(source)
        self.catalog = catalog
        self.default_id = catalog.default_id if catalog else "default"
        self.default_history = History(Version("original", "Original", motion, motion_id=self.default_id))
        self.histories = OrderedDict({self.default_id: self.default_history})
        self.counters = {}
        self.jobs = {}
        self.active_replacement = None
        self.sample_name = catalog.entries[self.default_id]["name"] if catalog else (
            "Walking turn" if source.stem == SAMPLE else source.stem
        )
        self.robot, self.mesh_files = robot_geometry(scene)
        self.vendor = vendor
        self.generator = generator
        self.neural = neural
        self.policy = PROFILES[decision_profile]
        self.lock = Lock()

    @property
    def original(self):
        return self.default_history.original

    @property
    def selection_epoch(self):
        return self.default_history.epoch

    def history(self, motion_id):
        """Called under the workspace lock. Keep the default and pending source resident."""
        if motion_id in self.histories:
            self.histories.move_to_end(motion_id)
            return self.histories[motion_id]
        if self.catalog is None:
            raise KeyError(motion_id)
        motion = self.catalog.load(motion_id)
        history = History(Version("original", "Original", motion, motion_id=motion_id),
                          counter=self.counters.get(motion_id, 0))
        if len(self.histories) == MAX_RESIDENT_SOURCES:
            pinned = {self.default_id}
            if self.active_replacement:
                pinned.add(self.active_replacement[0][0])
            victim = next(key for key in self.histories if key not in pinned)
            self.counters[victim] = self.histories.pop(victim).counter
        self.histories[motion_id] = history
        return history

    def view(self, motion_id, version_id):
        with self.lock:
            history = self.history(motion_id)
            selected = history.versions[version_id]
            versions = [version.metadata() for version in history.versions.values()]
        return {"track": selected.preview(), "history": versions, "selection_epoch": history.epoch}

    def edit(self, instruction: str, version_id: str, selection=None, *, dispatch_only=False,
             motion_id=None, boundary_mode="both") -> dict:
        started = perf_counter()
        trace = {
            "stages": {"parsed": False, "validated": False, "direct_completed": False,
                       "kimodo_dispatchable": False, "kimodo_dispatched": False, "kimodo_completed": False}
        }
        with self.lock:
            history = self.history(motion_id or self.default_id)
            current = history.versions.get(version_id)
            versions = dict(history.versions)
        if current is None:
            return {"message": "The track and its selection have expired. Reload the original.",
                    "status": "needs_clarification", "decision": {**trace, "reason": "version_expired"}}

        selection_error = None
        bounds = None
        motions = {key: {"duration_s": version.motion.duration} for key, version in versions.items()}
        if self.policy.selection:
            bounds, selection_error = selected_interval(
                selection, current.id, history.epoch, current.motion.duration,
            )
            if bounds is not None:
                motions[current.id]["selection_s"] = bounds
        context = {
            "current_version": current.id,
            "original_version": history.original.id,
            "previous_version": current.parent,
            "versions": motions,
        }
        try:
            version, plan = resolve_edit(instruction, context, self.neural, self.policy, trace, selection_error)
            source = versions[version]
            trace.update(plan=plan, source_version=version)
            trace["stages"]["parsed"] = True
            if self.policy.selection and bounds is not None and needs_selection(instruction):
                target = plan["scope"]["start_s"], plan["scope"]["end_s"]
                if version != current.id or target != bounds:
                    raise Rejected("selection_scope_conflict", "The plan must use the selected range on its track.")
            validate_plan(source.motion, plan, instruction, self.policy, trace)
            if plan["operation"] == "replace":
                bounds = plan["scope"]
                try:
                    boundary = resolve_boundary(source.motion, bounds["start_s"], bounds["end_s"],
                                                boundary_mode, stable=self.policy.stable_frames)
                except ValueError as error:
                    raise Rejected("boundary_conflict", str(error), "invalid_edit") from error
                trace["boundary"] = boundary.plan_fields(source.motion.fps)
            trace["stages"]["validated"] = True
        except Rejected as error:
            trace["reason"] = error.reason
            return {"message": str(error), "status": error.status, "decision": trace}
        except ValueError as error:
            trace["reason"] = "invalid_sampled_range"
            return {"message": str(error), "status": "invalid_edit", "decision": trace}

        stats = {}
        if trace.get("route") == "neural":
            stats["nlp"] = {**plan, "parser": trace["parser"], "scope_relation": trace["scope_relation"]}
        if plan["operation"] == "replace":
            if self.generator is None:
                trace["reason"] = "kimodo_unavailable"
                return {"message": "Kimodo is unavailable in this session.", "status": "unsupported",
                        "decision": trace}
            trace["stages"]["kimodo_dispatchable"] = True
            if dispatch_only:
                return {"status": "dispatchable", "stats": stats, "decision": trace}
            bounds = plan["scope"]
            replacement = (bounds["start_s"], bounds["end_s"], plan["parameters"]["prompt"])
            return self.start_replacement(source, replacement, stats, trace, boundary_mode)

        result = self.apply_direct(source, plan, stats, started)
        trace["stages"]["direct_completed"] = result["status"] == "completed"
        if not trace["stages"]["direct_completed"]:
            trace["reason"] = "direct_execution_failed"
        return {**result, "decision": trace}

    def apply_direct(self, source: Version, step: dict, stats: dict, started: float) -> dict:
        try:
            motion, label = self.execute_direct(source.motion, step, stable=self.policy.stable_frames)
        except ValueError as error:
            return {"message": str(error), "status": "invalid_edit"}
        return self.complete(source, motion, label, stats, started)

    def complete(self, source: Version, motion: G1Trajectory, label: str, stats: dict, started: float) -> dict:
        with self.lock:
            history = self.history(source.motion_id)
            history.counter += 1
            variant = Version(uuid4().hex, label, motion, source.id, source.motion_id,
                              history.counter, source.number)
            track = variant.preview()
            history.versions[variant.id] = variant
            if len(history.versions) > MAX_EDITS + 1:
                oldest = next(key for key in history.versions if key != "original")
                history.versions.pop(oldest)
        return {"status": "completed", "track": track, "stats": stats,
                "elapsed_ms": round((perf_counter() - started) * 1000, 1)}

    def start_replacement(self, source: Version, replacement: tuple, metadata: dict, decision: dict, boundary_mode: str) -> dict:
        # Kimodo uses a single persistent worker. Keep one active job and no queue.
        signature = (source.motion_id, source.id, replacement, boundary_mode)
        with self.lock:
            if self.active_replacement is not None:
                active_signature, active_key = self.active_replacement
                if signature == active_signature:
                    return self.jobs[active_key]
                decision["reason"] = "kimodo_busy"
                return {"status": "busy", "message": "Kimodo is generating another edit. Try again when it finishes.",
                        "decision": decision}
            while len(self.jobs) >= MAX_EDITS:
                self.jobs.pop(next(iter(self.jobs)))
            key = uuid4().hex
            dispatched = {**decision, "stages": {**decision["stages"], "kimodo_dispatched": True}}
            pending = {"status": "pending", "job": key, "decision": dispatched, "stats": metadata}
            self.jobs[key] = pending
            self.active_replacement = (signature, key)
            try:
                Thread(target=self.run_replacement, args=(key, source, replacement, metadata, dispatched, boundary_mode),
                       daemon=True).start()
            except Exception:
                LOGGER.exception("Could not start Kimodo job %s", key)
                self.jobs.pop(key)
                self.active_replacement = None
                decision["reason"] = "kimodo_launch_failed"
                return {"status": "generation_failed", "message": "Could not start generation. Please retry.",
                        "decision": decision}
        return pending

    def run_replacement(self, key: str, source: Version, replacement: tuple, metadata: dict, decision: dict, boundary_mode: str) -> None:
        started = perf_counter()
        try:
            flags = {"stable": True} if self.policy.stable_frames else {}
            if boundary_mode != "both":
                flags["boundary_mode"] = boundary_mode
            motion, stats = self.generator.replace(source.motion, *replacement, **flags)
            result = self.complete(source, motion, "Kimodo replacement", {**stats, **metadata}, started)
        except (ValueError, OSError, RuntimeError) as error:
            result = {"message": str(error), "status": "generation_failed"}
        except Exception:
            LOGGER.exception("Unexpected error in Kimodo job %s", key)
            result = {"message": "Generation failed unexpectedly. Please retry.", "status": "generation_failed"}
        completed = result["status"] == "completed"
        result["decision"] = {**decision, "stages": {**decision["stages"], "kimodo_completed": completed}}
        if not completed:
            result["decision"]["reason"] = "kimodo_generation_failed"
        with self.lock:
            self.jobs[key] = result
            self.active_replacement = None

    @staticmethod
    def execute_direct(motion: G1Trajectory, step: dict, *, stable=False) -> tuple[G1Trajectory, str]:
        bounds = step["scope"]
        start, end = bounds["start_s"], bounds["end_s"]
        operation = step["operation"]
        if operation == "crop":
            if stable:
                left, right = frame_interval(motion, start, end, anchors=False)
                return G1Trajectory(motion.qpos[left:right].copy(), motion.fps), "Crop"
            return motion.crop(start, end), "Crop"
        if operation == "retime":
            factor = step["parameters"]["speed_factor"]
            label = f"{factor:g}× on {start:g}–{end:g} s"
            return retime_interval(motion, start, end, factor, stable=stable), label
        raise ValueError("Use a crop, speed edit, or bounded motion replacement.")


class WebServer(ThreadingHTTPServer):
    def __init__(self, address: tuple, workspace: Workspace):
        self.workspace = workspace
        super().__init__(address, Handler)


class Handler(BaseHTTPRequestHandler):
    def send_json(self, payload: dict, status: int = 200) -> None:
        data = json.dumps(payload, separators=(",", ":"), allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        url = urlsplit(self.path)
        path = url.path
        workspace = self.server.workspace
        if path == "/api/library":
            self.send_json({"motions": workspace.catalog.public() if workspace.catalog else []})
            return
        if path == "/api/track":
            query = parse_qs(url.query)
            motion_id = query.get("motion", [workspace.default_id])[0]
            version = query.get("version", ["original"])[0]
            try:
                payload = workspace.view(motion_id, version)
            except (KeyError, ValueError, OSError):
                self.send_json({"message": "This source or version is unavailable. Reload Original."}, 404)
            else:
                self.send_json(payload)
            return
        if path == "/api/workspace":
            self.send_json({"sample": workspace.sample_name, "robot": workspace.robot,
                            **workspace.view(workspace.default_id, "original"),
                            "catalog_enabled": workspace.catalog is not None,
                            "source_cache": MAX_RESIDENT_SOURCES,
                            "history_limit": MAX_EDITS,
                            "replacement_example": DEMO_INSTRUCTION,
                            "neural_example": NEURAL_EXAMPLE if workspace.neural is not None else None,
                            "parser": workspace.neural.parser_name if workspace.neural is not None else None,
                            "selection_epoch": workspace.selection_epoch if workspace.policy.selection else None})
            return
        if path.startswith("/api/jobs/"):
            with workspace.lock:
                result = workspace.jobs.get(path.removeprefix("/api/jobs/"))
            self.send_json(result or {"message": "Generation job expired."}, 200 if result else 404)
            return

        static = {
            "/": "index.html", "/app.js": "app.js", "/viewer.js": "viewer.js", "/style.css": "style.css",
            "/chair-demo.html": "chair-demo.html", "/chair-demo.js": "chair-demo.js",
            "/chair-edit.html": "chair-edit.html", "/chair-edit.js": "chair-edit.js",
        }
        if path in static:
            file = PROJECT / "web" / static[path]
        elif path == "/api/chair-prototype":
            file = CHAIR_DEMO_DATA
        elif path.startswith("/thumb/") and workspace.catalog:
            preview = path.removeprefix("/thumb/")
            if not preview.endswith(".jpg") or preview.removesuffix(".jpg") not in workspace.catalog.entries:
                self.send_error(404)
                return
            file = workspace.catalog.folder / "thumbnails" / preview
        elif path.startswith("/vendor/") and path[8:] in VENDOR_FILES:
            file = workspace.vendor / path[8:]
        elif path.startswith("/robot/") and path[7:] in workspace.mesh_files:
            file = workspace.mesh_files[path[7:]]
        else:
            self.send_error(404)
            return

        if not file.is_file():
            self.send_error(404)
            return
        with file.open("rb") as stream:
            self.send_response(200)
            content_type = mimetypes.guess_type(file.name)[0] or "application/octet-stream"
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(file.stat().st_size))
            self.send_header("Cache-Control", "public, max-age=3600" if path.startswith(("/vendor/", "/robot/")) else "no-cache")
            self.end_headers()
            shutil.copyfileobj(stream, self.wfile)

    def do_POST(self) -> None:
        if urlsplit(self.path).path != "/api/edit":
            self.send_error(404)
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if self.headers.get_content_type() != "application/json" or not 0 < size <= 8192:
                raise ValueError("Expected a JSON edit request.")
            data = json.loads(self.rfile.read(size))
            instruction = data["instruction"]
            version_id = data["version"]
            if not isinstance(instruction, str) or not instruction.strip() or not isinstance(version_id, str):
                raise ValueError("An edit needs an instruction and a source version.")
            motion_id = data.get("motion")
            if motion_id is not None and not isinstance(motion_id, str):
                raise ValueError("Expected a motion identifier.")
            result = self.server.workspace.edit(instruction, version_id, data.get("selection"),
                                                motion_id=motion_id, boundary_mode=data.get("boundary_mode", "auto"))
        except (KeyError, TypeError, ValueError) as error:
            self.send_json({"message": str(error), "status": "invalid"}, 400)
            return
        self.send_json(result)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sonic-root", type=Path, default=DEFAULT_SONIC)
    parser.add_argument("--viewer-root", type=Path, default=DEFAULT_VIEWER)
    parser.add_argument("--kimodo-root", type=Path, default=DEFAULT_KIMODO)
    parser.add_argument("--library", type=Path, help="Validated motion library index.")
    parser.add_argument("--source", type=Path, help="G1 reference CSV directory or edited NPZ.")
    parser.add_argument("--port", type=int, default=8786)
    neural_group = parser.add_mutually_exclusive_group()
    neural_group.add_argument("--nlp-heads", type=Path, help="Enable the original hierarchical NLP parser.")
    neural_group.add_argument("--structured-nlp", type=Path, help="Enable the optimized hierarchical NLP parser.")
    parser.add_argument("--nlp-device", default="cpu")
    parser.add_argument("--decision-profile", choices=tuple(PROFILES), default="E")
    parser.add_argument("--prewarm", action="store_true", help="Load the Kimodo worker before serving requests.")
    args = parser.parse_args()

    sonic = args.sonic_root.resolve()
    sys.path.insert(0, str(sonic))
    deploy = sonic / "gear_sonic_deploy"
    source = args.source or deploy / "reference" / "example" / SAMPLE
    vendor = args.viewer_root / "scene_recon" / "web" / "vendor"
    scene = deploy / G1_SCENE
    generator = KimodoClient(args.kimodo_root.resolve(), scene)
    neural = None
    if args.nlp_heads:
        from hierarchical_nlp import NeuralParser

        neural = NeuralParser(args.nlp_heads, device=args.nlp_device)
    elif args.structured_nlp:
        from structured_nlp import StructuredParser

        neural = StructuredParser(args.structured_nlp, device=args.nlp_device)
    catalog = MotionCatalog(args.library, WORKSPACE, scene) if args.library else None
    if catalog:
        entry = catalog.entries[catalog.default_id]
        source = catalog.folder / entry["file"]
    workspace = Workspace(source.resolve(), scene, vendor, generator, neural, args.decision_profile, catalog)
    try:
        with WebServer(("127.0.0.1", args.port), workspace) as server:
            if args.prewarm:
                print("Loading Kimodo before startup…", flush=True)
                try:
                    ready = generator.prewarm()
                except (ValueError, OSError, RuntimeError) as error:
                    print(f"Kimodo preload failed: {error}. The server will retry on a replacement request.",
                          file=sys.stderr, flush=True)
                    generator.close()
                else:
                    print(f"Kimodo loaded in {ready['load_seconds']:.1f} s", flush=True)
            print(f"Language2Motion at http://127.0.0.1:{server.server_port}/", flush=True)
            server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        generator.close()


if __name__ == "__main__":
    main()

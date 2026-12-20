"""Exercise the real chair editing page and sample the rendered Three.js scene."""
import argparse
import json
import math
from pathlib import Path

from playwright.sync_api import expect, sync_playwright


COMMANDS = [
    ("Sit on chair B instead of chair A.", "B"),
    ("Walk to chair B and sit down.", "B"),
    ("Sit on the orange chair.", "B"),
    ("Change the sitting target to chair B.", "B"),
    ("Switch from chair A to chair B.", "B"),
    ("Sit on chair A instead of chair B.", "A"),
    ("Sit on the teal chair.", "A"),
    ("Return to chair A.", "A"),
]
ERRORS = [
    ("Make the robot dance.", "Try an instruction"),
    ("Sit on chair C.", "That chair is unavailable"),
    ("Sit on chair A or chair B.", "Choose one target chair"),
    ("Switch from chair B to chair B.", "different source and target"),
]


def install_render_probe(page):
    page.evaluate("""async () => {
        const { Scene, PerspectiveCamera } = await import('three');
        const probe = window.chairRenderProbe = {};
        const sceneUpdate = Scene.prototype.updateMatrixWorld;
        const cameraUpdate = PerspectiveCamera.prototype.updateMatrixWorld;
        Scene.prototype.updateMatrixWorld = function (...args) {
            const robot = this.children.find(child => child.isGroup);
            if (robot) probe.robot = robot.position.toArray();
            probe.seats = this.children.filter(child =>
                child.geometry?.type === 'BoxGeometry' && child.geometry.parameters.depth === .025
            ).map(child => ({
                position: child.position.toArray(),
                rotation: child.quaternion.toArray(),
                size: Object.values(child.geometry.parameters).slice(0, 3)
            }));
            return sceneUpdate.apply(this, args);
        };
        PerspectiveCamera.prototype.updateMatrixWorld = function (...args) {
            probe.camera = [...this.position.toArray(), ...this.quaternion.toArray()];
            return cameraUpdate.apply(this, args);
        };
    }""")


def snapshot(page):
    return page.evaluate("window.chairRenderProbe")


def set_time(page, seconds):
    page.locator("#timeline").evaluate("""(slider, time) => {
        slider.value = time;
        slider.dispatchEvent(new Event('input', { bubbles: true }));
    }""", seconds)


def submit(page, command):
    page.locator("#instruction").fill(command)
    page.locator("#apply").click()


def run(url, output):
    output.mkdir(parents=True, exist_ok=False)
    with sync_playwright() as playwright, playwright.chromium.launch(args=[
        "--no-sandbox", "--disable-dev-shm-usage", "--enable-unsafe-swiftshader",
        "--use-gl=angle", "--use-angle=swiftshader",
    ]) as browser:
        page = browser.new_page(viewport={"width": 1440, "height": 930})
        errors, http_errors, posts = [], [], []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.on("response", lambda response: http_errors.append(response.url)
                if response.status >= 400 and not response.url.endswith("/favicon.ico") else None)
        page.on("request", lambda request: posts.append(request.url) if request.method == "POST" else None)

        assert page.goto(url + "chair-edit.html", timeout=90_000).ok
        expect(page.locator("#apply")).to_be_enabled(timeout=90_000)
        expect(page.locator("#viewport canvas")).to_have_count(1)
        expect(page.locator("#original")).to_have_attribute("aria-pressed", "true")
        expect(page.locator("#play")).to_have_attribute("aria-label", "Pause")
        expect(page.locator(".scene-marker")).to_have_text(["Chair A", "Chair B"])
        page.wait_for_function("Number(document.querySelector('#timeline').value) > .1")
        page.locator("#play").click()
        expect(page.locator("#play")).to_have_attribute("aria-label", "Play")

        fixture = page.request.get(url + "api/chair-prototype").json()
        tracks = {track["id"]: track["qpos"] for track in fixture["tracks"]}
        a, b = tracks["original_A"], tracks["connector_and_sit_B"]
        assert a[0] == b[0]
        assert a[-1][7:] == b[-1][7:]
        assert math.isclose(math.dist(a[-1][:3], b[-1][:3]), .72, abs_tol=2e-6)
        install_render_probe(page)
        page.locator("#timeline").press("Home")
        start_a = snapshot(page)
        assert start_a["robot"] == a[0][:3]
        assert len(start_a["seats"]) == 2
        page.locator("#timeline").press("End")
        seated_a = snapshot(page)
        assert seated_a["robot"] == a[-1][:3]
        assert seated_a["robot"][2] < start_a["robot"][2] - .2
        page.locator("#timeline").blur()
        page.screenshot(path=str(output / "original-chair-a.png"))

        commands = []
        for command, target in COMMANDS:
            submit(page, command)
            expect(page.locator("#edited")).to_have_attribute("aria-pressed", "true")
            expect(page.locator("#play")).to_have_attribute("aria-label", "Pause")
            expect(page.locator("#status")).to_contain_text(f"Chair {target} loaded")
            expect(page.locator("#edit-plan")).to_contain_text("Precomputed trajectory")
            expect(page.locator("#track-info")).to_contain_text(f"Chair {target}")
            assert float(page.locator("#timeline").input_value()) < 1
            commands.append({"instruction": command, "target": target})

            if command == COMMANDS[0][0]:
                expect(page.locator("#edit-plan")).to_contain_text("0.72 m")
                expect(page.locator("#edit-plan")).to_contain_text("Connection + seated motion")
                page.locator("#play").click()
                page.locator("#timeline").press("Home")
                assert snapshot(page)["robot"] == a[0][:3]
                # The rejected target-anchor trial shares B's endpoint. Check the route too.
                assert math.dist(b[81][:3], tracks["end_anchor_B"][81][:3]) > .01
                set_time(page, 2.7)
                assert math.dist(snapshot(page)["robot"], b[81][:3]) < 1e-8
                page.locator("#timeline").press("End")
                seated_b = snapshot(page)
                assert seated_b["robot"] == b[-1][:3]
                assert seated_b["seats"] == seated_a["seats"]
                assert seated_b["camera"] == seated_a["camera"]
                page.locator("#timeline").blur()
                page.screenshot(path=str(output / "edited-chair-b.png"))

                page.locator("#original").click()
                assert snapshot(page)["robot"] == a[-1][:3]
                page.locator("#edited").click()
                assert snapshot(page)["robot"] == b[-1][:3]

        expect(page.locator("#edit-plan")).to_contain_text("Original reference")
        page.locator("#play").click()
        page.locator("#timeline").press("End")
        assert snapshot(page)["robot"] == a[-1][:3]

        # Real orbit and wheel events change only the camera. Reset restores its pose.
        canvas = page.locator("#viewport canvas")
        box = canvas.bounding_box()
        x, y = box["x"] + box["width"] * .38, box["y"] + box["height"] * .48
        baseline = snapshot(page)
        page.mouse.move(x, y)
        page.mouse.down()
        page.mouse.move(x + 95, y + 40, steps=10)
        page.mouse.up()
        orbit = snapshot(page)
        assert math.dist(orbit["camera"], baseline["camera"]) > .1
        page.mouse.wheel(0, -450)
        page.wait_for_function("(before) => window.chairRenderProbe.camera.some((x,i) => Math.abs(x-before[i]) > .01)",
                               arg=orbit["camera"])
        page.locator("#reset").click()
        reset = snapshot(page)
        assert math.dist(reset["camera"], baseline["camera"]) < 1e-8
        assert reset["robot"] == seated_a["robot"] and reset["seats"] == seated_a["seats"]

        submit(page, COMMANDS[0][0])
        page.locator("#play").click()
        set_time(page, 3.1)
        stopped = snapshot(page)
        time = page.locator("#timeline").input_value()
        for command, message in ERRORS:
            submit(page, command)
            expect(page.locator("#status")).to_have_attribute("data-state", "attention")
            expect(page.locator("#status")).to_contain_text(message)
            expect(page.locator("#track-info")).to_contain_text("Chair B")
            expect(page.locator("#play")).to_have_attribute("aria-label", "Play")
            assert page.locator("#timeline").input_value() == time and snapshot(page) == stopped
        assert not posts

        assert page.goto(url + "chair-demo.html").ok
        expect(page.locator("#chair-track")).to_be_enabled(timeout=90_000)
        expect(page.locator("#chair-track option")).to_have_count(3)
        page.locator("#chair-track").select_option("connector_and_sit_B")
        page.locator("#chair-play").click()
        expect(page.locator("#chair-play")).to_have_text("Pause")
        expect(page.locator("#viewport canvas")).to_have_count(1)

        assert page.goto(url).ok
        expect(page.locator("#apply")).to_be_enabled(timeout=90_000)
        expect(page.locator("#viewport canvas")).to_have_count(1)
        page.locator("#instruction").fill("Crop from 1 to 3 seconds.")
        with page.expect_response("**/api/edit") as saved:
            page.locator("#apply").click()
        result = saved.value.json()
        assert result["status"] == "completed" and len(result["track"]["qpos"]) == 100
        expect(page.locator("#track-info")).to_contain_text("100 frames")
        assert not errors and not http_errors, (errors, http_errors)
        (output / "summary.json").write_text(json.dumps({
            "browser": browser.version,
            "commands": commands,
            "error_cases": [command for command, _ in ERRORS],
            "initial_root_m": start_a["robot"],
            "rendered_seated_root_m": {"A": seated_a["robot"], "B": seated_b["robot"]},
            "fixed_rendered_chairs": seated_b["seats"],
            "seated_root_shift_m": math.dist(seated_a["robot"], seated_b["robot"]),
            "connection_plus_seated_motion_route_verified": True,
            "play_pause_seek_orbit_zoom_reset": True,
            "original_and_edited_restored_at_same_playhead": True,
            "chair_page_post_requests": 0,
            "chair_demo_playback": True,
            "main_editor_crop_frames": 100,
            "page_errors": errors,
            "http_errors": http_errors,
        }, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:18787/")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.url, args.output)

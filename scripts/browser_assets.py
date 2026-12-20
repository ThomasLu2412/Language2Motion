"""Verify all six historical source previews, the library thumbnail and chairs replay."""
import argparse
import json
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

SOURCES = [
    "walking_quip_360_r_002__a428", "squat_001__a359", "forward_lunge_r_001__a359_m",
    "neutral_kick_r_001__a543", "macarena_001__a545", "tired_one_leg_jumping_r_001__a359",
]


def run(url, output):
    output.mkdir(exist_ok=False, parents=True)
    with sync_playwright() as p, p.chromium.launch(args=[
        "--no-sandbox", "--disable-dev-shm-usage", "--enable-unsafe-swiftshader",
        "--use-gl=angle", "--use-angle=swiftshader",
    ]) as browser:
        page = browser.new_page(viewport={"width": 1440,"height": 930})
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto(url)
        expect(page.locator("#apply")).to_be_enabled(timeout=90000)
        catalog = page.request.get(url+"api/library").json()["motions"]
        rows = {row["motion_id"]:row for row in catalog}
        sampled = []
        for clip in SOURCES:
            motion = "sonic-" + clip
            page.locator("#sample").click()
            page.locator("#motion-search").fill(motion)
            button = page.locator(f'[data-motion="{motion}"]')
            expect(button).to_be_visible()
            image = button.locator("img")
            expect(image).to_be_visible()
            assert image.evaluate("(img) => img.complete || new Promise(resolve => img.addEventListener('load', () => resolve(true), {once:true}))")
            assert image.evaluate("(img) => img.naturalWidth") == 144
            if clip == SOURCES[0]:
                page.screenshot(path=str(output/"library-thumbnail.png"))
            button.click()
            expect(page.locator("#motion-library")).to_be_hidden()
            expect(page.locator("#sample")).to_contain_text(rows[motion]["name"])
            expect(page.locator("#track-info")).to_contain_text(f'{rows[motion]["frames"]} frames')
            sampled.append(rows[motion])
        page.goto(url+"chair-demo.html")
        expect(page.locator("#chair-track")).to_be_enabled(timeout=90000)
        for label in ("Chair A","Chair B"):
            expect(page.locator(".scene-marker").filter(has_text=label)).to_be_visible()
        page.locator("#chair-track").select_option("connector_and_sit_B")
        page.locator("#chair-play").click()
        expect(page.locator("#chair-play")).to_have_text("Pause")
        page.wait_for_timeout(4850)
        page.locator("#chair-play").click()
        page.screenshot(path=str(output/"two-chair-preview.png"))
        assert not errors, errors
        (output/"summary.json").write_text(json.dumps(dict(browser=browser.version,
            historical_sources=sampled, thumbnail_verified=True, chair_scene_verified=True,
            page_errors=errors), indent=2))


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--url", default="http://127.0.0.1:29868/")
    cli.add_argument("--output",type=Path,required=True)
    args=cli.parse_args()
    run(args.url,args.output)

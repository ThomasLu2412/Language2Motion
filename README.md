# Language2Motion

**Edit Unitree G1 motions with English instructions.** Search a catalog of 1,173 reference motions, crop or retime a sequence, or ask Kimodo to generate a new segment. Inspect the edit plan and compare versions in the same 3D viewer.

[简体中文](README_zh.md) · [Demos](assets/demos/README.md) · [Quick start](#quick-start) · [Results](#results) · [T0 checkpoint](checkpoints/README.md)

![The G1 motion editor with a timeline, an English instruction and an edit plan](assets/images/ui-main.png)

## Three edits in motion

### Raise both hands, hold, then lower them

![Left to right, the original dance, the generated gesture and the blended result](assets/demos/gesture-sequence-42.gif)

The **left** panel shows the original dance. The **middle** panel replaces seconds 17–21. The **right** panel blends the same generated motion into the surrounding poses. Watch the arms as the gesture starts and ends. [Full clip](assets/demos/gesture-sequence-42.mp4) · [Blending method](docs/04-generative-replacement.md)

### Change the ending

> Change the ending so that the person stops walking and turns around.

![Original walking turn, both endpoints preserved, and Auto with the final pose released](assets/demos/08-adaptive-ending-turn.gif)

From left to right, compare the source, **Preserve both** and **Auto**. With the same prompt and seed, fixing the final pose produced nearly a full turn. Auto kept the starting pose and let the robot finish facing the other way, after about half a turn. [Full clip](assets/demos/08-adaptive-ending-turn.mp4) · [Heading trace](assets/figures/chart-adaptive-turn.svg)

### Switch chairs

> Sit on chair B instead of chair A.

![Original sit on teal Chair A, final pose constraint on Chair B, and a generated approach joined to the transferred sitting motion](assets/demos/10-chair-ab-retargeting.gif)

Both chairs stay fixed. The **left** panel shows the source. The **middle** and **right** panels target the orange chair 0.72 m away. On the right, Kimodo generates the approach and the robot completes the original sitting motion at the new location. The separate chair page selects **precomputed trajectories** by language. [Full comparison](assets/demos/10-chair-ab-retargeting.mp4) · [Browser recording](assets/demos/11-chair-language-live.mp4) · [Geometry](docs/06-scene-retargeting.md)

## Quick start

To view the results without installing models, open the [recorded demos](assets/demos/README.md). To run the editor, use Linux, Python 3.12, a CUDA GPU and a WebGL browser.

1. Prepare [Kimodo and its text encoder](https://github.com/nv-tlabs/kimodo), [DistilBERT](https://huggingface.co/distilbert/distilbert-base-uncased), the G1 scene and meshes, and a SONIC library with trajectory files. The [catalog](configs/motion-index.json) contains metadata only. The [setup guide](docs/08-reproduction.md) covers asset paths, conversion and optional chair replay data.
2. From the repository root, use the Kimodo Python environment with a compatible [PyTorch build](https://pytorch.org/get-started/locally/). Install dependencies and download the [T0 weights](checkpoints/README.md).

```bash
python -m pip install -r requirements.txt
gh release download v1.0.0 --pattern structured.pt --dir checkpoints
cp .env.example .env
```

3. Edit the paths in `.env`, then load them in the shell. If your Kimodo checkout lacks `local_setup/run.sh`, configure `L2M_KIMODO_RUNNER` as described in the setup guide.

```bash
source .env
bash launch.sh --gpu 0 --port 18787 --prewarm
```

Open [the editor](http://127.0.0.1:18787/). With `L2M_CHAIR_DATA` configured, try [chair editing](http://127.0.0.1:18787/chair-edit.html) or [the three-way comparison](http://127.0.0.1:18787/chair-demo.html). For remote access, see the [SSH instructions](docs/09-demo-guide.md).

### Try an edit

Select **Walking turn** in the [motion library](assets/images/ui-library.png). Start each example from **Original** with a clear selection and **Auto** boundaries. To build on an edit, choose that version under **Edited** and check its [parent](assets/images/ui-version.png).

| English instruction | Expected edit |
|---|---|
| `Crop from 1 to 3 seconds.` | Keep 100 frames at 50 Hz. |
| `Speed up by 25% from 2 to 5 seconds.` | Retime only that interval at 1.25×. The track shrinks from 455 to 425 frames. |
| `Have the initial 3.35 seconds become raising both hands to shoulder height and holding them there.` | Use the [neural parser](assets/images/ui-neural-plan.png) and generate a new opening with the end anchored. |

[More instructions](docs/09-demo-guide.md) · [Edit plan](assets/images/ui-edit-plan.png) · [Boundary controls](assets/images/ui-boundary.png)

## How it works

1. **Parse the request.** Rules handle explicit commands. For eligible paraphrases, a six-layer DistilBERT encoder and seven prediction heads identify the operation, text spans and their roles. We trained the heads and fine-tuned the last four layers on 12,800 synthetic instructions.
2. **Validate the plan.** The decoder binds parameters to the original text. The editor checks the source version, selection, interval and units before executing an edit.
3. **Edit the trajectory.** Cropping extracts frames. Global retiming changes the playback rate, while local retiming resamples a single interval. For replacement, Kimodo generates motion between the required anchors. The editor restores world coordinates and blends up to 0.30 s at each retained boundary.
4. **Compare versions.** Each edit records its parent. A background generation returns to the source history even when you switch to another motion.

[System architecture](docs/01-system-overview.md) · [Language model](docs/02-language-understanding.md) · [Trajectory editing](docs/03-motion-editing.md) · [Adaptive boundaries](docs/05-adaptive-boundaries.md)

## Results

**Language understanding.** Five fixed regression suites contain 761 development examples. Under the same T0 + E-final evaluation protocol, correct decisions include both correct plans and correct rejections.

| Parser | Correct decisions | Correct plans | Incorrect plans |
|---|---:|---:|---:|
| Rules | 223 / 761 | 24 | 0 |
| Neural path with shared checks | 540 / 761 | 346 | 59 |
| Hybrid | **552 / 761 (72.54%)** | **358** | 58 |

The hybrid system issued 416 plans, of which **86.06%** were correct. Coverage dropped on independently written commands. See the [independent diagnostic and ablations](docs/07-experiments.md) for the separate evaluation.

| Motion comparison | Before | After | Reduction |
|---|---:|---:|---:|
| Median root linear velocity jump | 0.7736 m/s | 0.0642 m/s | **91.70%** |
| Median joint velocity jump (RMS) | 8.2785 rad/s | 0.4678 rad/s | **94.35%** |
| Peak overlap with Chair B | 8.03 cm | 1.82 cm | **77.3%** |
| Frames with over 2 cm of overlap | 116 / 177 | 0 / 177 | 116 frames |

The first two rows compare 48 seams across 24 generations before and after blending. The last two compare the two methods in the single chair scene shown above. [Window comparison](assets/figures/chart-window-sweep.svg) · [Chair geometry](assets/figures/chart-chair-overlap.svg) · [Evaluation data](evaluation/)

**Limitations.** The editor supports one continuous interval per request. Generated motion can miss the prompt, slide or exceed joint limits. The viewer previews kinematics. Dynamics and physical robot execution remain untested. Use one service instance per user because browsers share history. [Details](docs/10-limitations.md)

## Repository

- [Source](src/) and [web UI](web/) implement planning, motion editing, generation and playback.
- [Scripts](scripts/) and [tests](tests/) cover conversion, experiments and browser checks.
- [Configuration](configs/), [data formats](data/) and [checkpoints](checkpoints/) describe the runtime inputs.
- [Paper](paper/) and [slides](slides/) are reserved for the system paper and presentation.

See [project contributions](docs/11-contributions.md) and [third-party acknowledgements](THIRD_PARTY.md) for the roles of DistilBERT, Kimodo, LLM2Vec, GEAR-SONIC, Unitree G1, MuJoCo, Three.js and PyTorch.

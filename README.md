[English](README.md) · [简体中文](README_zh.md)

# Language2Motion: Natural Language-Driven Humanoid Motion Editing and Scene Interaction

Language2Motion turns English instructions into edits on Unitree G1 reference motions. Select an action, crop or retime it, replace a segment with Kimodo, and inspect the result in a shared 3D viewer. The system provides an editable motion library, source-specific version histories, and a two-chair interaction demonstration.

![Language2Motion main editor with a generated G1 motion](assets/images/ui-main.png)

## Demonstrations

| Capability | Actual result |
|---|---|
| Cropping and retiming | [Edit plan](assets/images/ui-edit-plan.png), [source library](assets/images/ui-library.png), [version lineage](assets/images/ui-version.png) |
| Generative replacement | [Neural fallback and plan](assets/images/ui-neural-plan.png), [raise, hold and lower both hands](assets/demos/gesture-sequence-42.mp4), [turn and wave](assets/demos/jump-turn-wave-42.mp4), [right hand overhead](assets/demos/kick-hands-73.mp4) |
| Adaptive boundary constraints | [Boundary controls](assets/images/ui-boundary.png), [ending-turn comparison](assets/demos/08-adaptive-ending-turn.mp4) |
| Chair A/B interaction | [Scene comparison](assets/demos/10-chair-ab-retargeting.mp4), [language-controlled replay](assets/demos/11-chair-language-live.mp4), [page screenshot](assets/images/ui-chair-b.png) |

[Open the demo index with seeds and conditions](assets/demos/README.md).

## Key features

- Hybrid rule-based and neural parsing, with project-trained hierarchical multi-task DistilBERT heads.
- Structured edit plans, validated against the current track, selection, continuous time interval and supported units.
- Deterministic cropping and global/local retiming, plus constrained replacement through a persistent Kimodo worker.
- Adaptive endpoint constraints, motion-library search, explicit parent versions and asynchronous result handling.
- A two-chair retargeting prototype. Its English edit page replays the validated precomputed trajectories on fixed scene geometry.

## System architecture

```mermaid
flowchart LR
    I["English request + source version + selection"] --> R["Rule-based parser"]
    R -->|supported| P["Structured edit plan"]
    R -->|eligible fallback| N["DistilBERT + seven heads"]
    N --> D["Structured decoder"]
    D --> P
    P --> V["Execution validation"]
    V -->|crop / retime| E["Deterministic trajectory edits"]
    V -->|replace| K["Kimodo + selected keyframes"]
    K --> B["World recovery + boundary blending"]
    E --> H["Version history"]
    B --> H
    H --> W["Three.js visualization"]
    S["Scene retargeting prototype"] --> A["Saved A/B trajectories"]
    A --> W
```

## Method

**Language understanding.** The six-layer DistilBERT encoder provides 768-dimensional token features. Seven heads predict edit intent, BIO arguments, scope, adjustment axis, direction, crop polarity and actionability. The intent posterior forms a learned context for BIO tagging. Role-weighted token pooling supplies context for the relation heads. T0 uses 12,800 synthetic annotated instructions and fine-tunes the last four layers. The decoder binds values to source text spans, distinguishes speeds from durations, and passes structured plans through the execution contract.

**Motion edits.** Each G1 sample has 36 qpos values, comprising root XYZ, a WXYZ quaternion and 29 hinge angles. Crop uses a half-open time interval. Global retiming changes playback rate without resampling. Local retiming applies a symmetric cosine time warp, interpolates translation and joints linearly and uses SLERP for root orientation.

**Motion replacement.** Kimodo-G1-RP-v1 generates a bounded segment in canonical coordinates. The project restores world coordinates, resamples to source FPS and blends retained endpoints with a 0.30 s Smoothstep ramp, $w(u)=3u^2-2u^3$. Auto constrains endpoints that touch retained motion. The explicit settings are Preserve Both, Preserve Start, Preserve End and Free Both. Outside the edited interval, original poses are preserved.

**Scene retargeting.** For an observed seated pose, the target transform is $T_{\mathrm{goal}}=T_B T_A^{-1} T_{\mathrm{source}}$. The better of the two recorded trials migrates the reference seated tail and generates a connecting motion with Kimodo. The general editor and the precomputed chair replay expose separate execution paths.

## Installation

Use a prepared Python 3.12 environment. The verified runtime used PyTorch **2.8.0+cu128**, Transformers 5.1.0, NumPy 2.2.6, SciPy 1.18.1 and MuJoCo 3.3.7. Install the appropriate [PyTorch](https://pytorch.org/get-started/locally/) build for your GPU before installing [requirements.txt](requirements.txt) in that environment. Kimodo and its text encoder require their upstream setup. A compatible local checkout, checkpoints, G1 scene XML and meshes, and a SONIC library are external runtime assets. A browser with WebGL is required. Three.js and its license are included.

Get the project-trained T0 checkpoint from [the release instructions](checkpoints/README.md). The artifact has the seven heads and four fine-tuned encoder layers, and requires the separate DistilBERT base. The full SONIC collection, replay qpos and upstream model weights are external. [Reproduction guide](docs/08-reproduction.md) · [third-party terms](THIRD_PARTY.md).

## Quick start

Set the paths in [.env.example](.env.example) to match your installation. The commands below assume the external runtime assets described in the guide are ready.

```bash
export L2M_WORKSPACE=/path/to/asset-workspace
export SONIC_ROOT=/path/to/sonic
export KIMODO_ROOT=/path/to/kimodo
export L2M_ENCODER_DIR=/path/to/distilbert-base-uncased
export L2M_LIBRARY_INDEX=/path/to/validated/library/index.json
export L2M_CHAIR_DATA=/path/to/chair-prototype/web.json
gh release download v1.0.0 --pattern structured.pt --dir checkpoints
bash launch.sh --gpu 0 --port 18787 --prewarm
```

| Web page | Path |
|---|---|
| Motion editor | `http://127.0.0.1:18787/` |
| Chair language editing | `http://127.0.0.1:18787/chair-edit.html` |
| Chair method comparison | `http://127.0.0.1:18787/chair-demo.html` |

For remote use, forward the loopback port with `ssh -N -L 8787:127.0.0.1:18787 <host-alias>`, then use port 8787 in the local browser. The chair pages require their replay JSON and do not invoke Kimodo when playing the bundled experiment. See the [live demo guide](docs/09-demo-guide.md).

## Example instructions

For main editor rows, select **Walking turn** in the library, return to Original before each operation, and use Auto for replacements. The reference has 455 frames at 50 Hz.

| Page | Input | Preparation and expected result |
|---|---|---|
| Editor | `Crop from 1 to 3 seconds.` | No selection. Keeps 100 frames. |
| Editor | `Speed up by 25% from 2 to 5 seconds.` | No selection. Local 1.25× retime, 425 frames. |
| Editor | `Crop this section.` | Set the selection to 1.4–3.0 s. Keeps 80 frames. |
| Editor | `Replace the motion from 2 to 5 seconds with a person walks forward with both hands raised above their head.` | No selection. Rule path, both endpoints retained. |
| Editor | `Have the initial 3.35 seconds become raising both hands to shoulder height and holding them there.` | No selection. Neural fallback, only the end retained with Auto. |
| Editor | `Change the ending so that the person stops walking and turns around.` | No selection. Uses the final 3 s, with a free endpoint in Auto. |
| Editor | `Replace the entire motion with a person dancing.` | No selection. Auto can free both ends. The entire source must fit the replacement limit of 0.5–10 s. |
| Chair editor | `Sit on chair B instead of chair A.` | Starts on Chair A. Loads the precomputed B trajectory. |
| Chair editor | `Return to chair A.` | Run after the Chair B playback. Returns to the original trajectory. |

## Experimental results

The parsing ablation uses **T0 + E-final** and the same execution contract on 761 entries in five fixed regression suites. Those suites were used during development. Correct decisions include correct rejections. Issued-plan precision uses issued plans as its denominator.

| Parser | Correct decisions | Correct plans | Incorrect issued plans | Correct rejections | High-impact errors |
|---|---:|---:|---:|---:|---:|
| Rule-only | 223 | 24 | 0 | 199 / 199 | 0 |
| Neural pipeline | 540 | 346 | 59 | 194 / 199 | 35 |
| Hybrid | 552 | 358 | 58 | 194 / 199 | 35 |

Hybrid issued-plan precision is **358 / 416 = 86.06%**. The original independent 40-command diagnostic had 17 correct decisions, with 7 correct plans among 30 valid requests. Later tests on those same commands are regressions.

![Fixed-regression parser ablation showing valid and incorrect plans](assets/figures/chart-nlp-ablation.png)

- **Fusion.** Across 24 historical Kimodo generations and 48 seams, the median root linear velocity jump changed from **0.7736 to 0.0642 m/s** after fusion. The joint RMS velocity jump changed from **8.2785 to 0.4678 rad/s**. In the wider window the median per-seam joint RMS acceleration peak changed from **421.44 to 42.64 rad/s²**. The six window settings total 144 paired evaluations. [Window plot](assets/figures/chart-window-sweep.svg)
- **Adaptive constraints.** Thirteen targeted real generations tested the endpoint modes. The saved ending-turn case changed from about one full turn with fixed endpoints to about half a turn with a free ending. [Heading plot](assets/figures/chart-adaptive-turn.svg)
- **Chair retargeting.** For the 0.72 m target shift, peak geometric penetration at Chair B was **8.03 cm** with a terminal anchor and **1.82 cm** with the generated connector and migrated seated tail. Frames exceeding 2 cm decreased from **116 to 0** in this comparison. [Geometry plot](assets/figures/chart-chair-overlap.svg)
- **System validation.** The index covers 1,173 compatible references, including 580 with scene object metadata. The final project recorded 53 unit tests, seven main-editor Chromium demos and 12 chair-page input cases. [Protocols and detailed results](docs/07-experiments.md) · [Numerical evidence](evaluation/)

## Repository structure

| Path | Contents |
|---|---|
| [src](src/) and [web](web/) | Parsing, training, trajectory processing, generation worker, HTTP service and frontends |
| [scripts](scripts/) and [tests](tests/) | SONIC conversion, motion quality and retargeting experiments, browser checks and unit tests |
| [configs](configs/), [data](data/) and [checkpoints](checkpoints/) | Metadata, data format, environment notes and T0 instructions |
| [evaluation](evaluation/) and [docs](docs/) | Existing evaluation records, reproduction instructions and method documentation |
| [assets](assets/) | Screen captures, plots, videos and pinned browser rendering dependencies |
| [paper](paper/) and [slides](slides/) | Reserved for the course paper and presentation |

## Limitations

English coverage is limited outside supported patterns. A valid generated trajectory can miss the requested action, slip, penetrate geometry or exceed joint limits. The system edits and previews kinematics. It has no full dynamics validation or physical robot validation. The chair language page selects precomputed, real retargeting results for two fixed targets. [Detailed limitations](docs/10-limitations.md)

## Acknowledgements

The project uses [DistilBERT](https://huggingface.co/distilbert/distilbert-base-uncased), [Hugging Face Transformers](https://github.com/huggingface/transformers), [Kimodo](https://github.com/nv-tlabs/kimodo), [LLM2Vec](https://github.com/McGill-NLP/llm2vec), [NVIDIA GEAR-SONIC](https://github.com/NVlabs/GR00T-WholeBodyControl), [Unitree G1](https://www.unitree.com/g1), [MuJoCo](https://github.com/google-deepmind/mujoco), [Three.js](https://github.com/mrdoob/three.js) and [PyTorch](https://pytorch.org/). [Asset and license details](THIRD_PARTY.md) · [Project contributions](docs/11-contributions.md)

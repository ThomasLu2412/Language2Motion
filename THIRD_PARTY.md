# Third-party components and asset boundaries

| Component | Use and distribution |
|---|---|
| [DistilBERT](https://huggingface.co/distilbert/distilbert-base-uncased) and [Transformers](https://github.com/huggingface/transformers) | Pretrained language encoder and tokenizer. The base checkpoint is external. The T0 release artifact contains original project heads and four fine-tuned upstream encoder layers; see [the upstream Apache 2.0 terms](licenses/DistilBERT-Apache-2.0.txt). |
| [Kimodo](https://github.com/nv-tlabs/kimodo) and [LLM2Vec](https://github.com/McGill-NLP/llm2vec) | Kinematic diffusion generator and text encoder. Model packages, Kimodo weights, LLM2Vec adapters and Llama base weights remain external and follow upstream terms. |
| [GEAR-SONIC](https://github.com/NVlabs/GR00T-WholeBodyControl) and [Unitree G1](https://www.unitree.com/g1) | Reference motion and the G1 model/rendering geometry. This Git repository contains source/catalog metadata and rendered project evaluation outputs. Raw trajectory datasets, third-party meshes and chair reference archives are not redistributed in the repository. |
| [MuJoCo](https://github.com/google-deepmind/mujoco) | External geometry and kinematics runtime and offline evaluation renderer. |
| [Three.js](https://github.com/mrdoob/three.js) | Vendored pinned rendering runtime and controls. See [the included license](assets/vendor/scene_recon/web/vendor/LICENSE-three.txt) and [file provenance](assets/vendor/scene_recon/web/vendor/provenance.json). |
| [PyTorch](https://pytorch.org/) | External numerical runtime and model training framework. |

Each component retains its upstream terms. This repository does not assign a blanket open-source license to the project code or third-party resources.

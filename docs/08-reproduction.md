# 复现与资产准备

## 1. 经过验证的环境

Linux，Python 3.12，PyTorch 2.8.0+cu128，Transformers 5.1.0，NumPy 2.2.6，SciPy 1.18.1，MuJoCo 3.3.7。使用适用于系统驱动的 CUDA PyTorch wheel，之后在同一 Python 环境安装 `python -m pip install -r requirements.txt`。本项目没有验证所有 Linux、CUDA 和驱动组合。Playwright Chromium 只用于验收；图表或渲染另需 Matplotlib、FFmpeg 或 imageio-ffmpeg。

## 2. 资产配置

用 [.env.example](../.env.example) 作模板。所有路径均可在当前 shell 中 export，脚本不会读取带密钥的文件。README 的启动方式复用外部环境。

| 变量 | 含义 |
|---|---|
| L2M_WORKSPACE | SONIC 混合接触参考的路径根，索引中的 `Data/sonic_training_contact_v1/episodes/` 需在此路径下存在 |
| SONIC_ROOT | 对应已安装的 SONIC 工作树，包含 `gear_sonic_deploy/g1/scene_29dof.xml` 和 `g1/g1_29dof_old.xml` 及网格 |
| KIMODO_ROOT、L2M_PYTHON | Kimodo 工程以及可用的 Python 路径，缺省 Python 为其 `.venv/bin/python` |
| L2M_KIMODO_RUNNER | 可执行 worker 入口，收到 `python -B ...`。验收使用外部预配置 `$KIMODO_ROOT/local_setup/run.sh`。若无该本地入口，准备模型和缓存后可用本仓的 `scripts/kimodo-runner.sh`，并按 Kimodo 环境设定 CHECKPOINT_DIR、HF_HOME，runner 使用 Kimodo 的 .venv |
| L2M_ENCODER_DIR | DistilBERT base uncased，含模型、配置和分词器 |
| L2M_T0_PATH | 本项目的约 113 MiB T0 训练检查点，实际大小及哈希见 Release 和 [权重说明](../checkpoints/README.md) |
| L2M_LIBRARY_INDEX | 验证过的动作索引，原生 CSV 转换后的 NPZ 应放在索引根的 converted/ 下 |
| L2M_CHAIR_DATA | 两椅试验的 web.json 路径，用于两种网页回放。缺省时主编辑器仍可用 |
| SCENE_VIEWER_ROOT | 缺省使用仓库内置 Three.js；覆盖时应包含 scene_recon/web/vendor/ 树 |

完整 SONIC、接触参考、未确认可重分发的原始动作、原椅子轨迹和网格不随 Git 提供。可用自己的合法资产准备并通过外部路径指向。DistilBERT 底座来自 [模型页](https://huggingface.co/distilbert/distilbert-base-uncased)。按 [Kimodo 官方项目](https://github.com/nv-tlabs/kimodo) 配置 Kimodo-G1-RP-v1 及其依赖的 Llama / LLM2Vec 权重。设备选择和 TEXT_ENCODER_DEVICE 可按本机资源配置，本文验收使用一张 CUDA GPU 和 CPU 文本编码。

## 3. 动作库与双椅可复现入口

保留的 [索引](../configs/motion-index.json) 是全量 1,173 条轨迹证据。若已在外部工作区整理好库，直接使用其索引。或在具备原 SONIC 工作树和混合接触参考目录时运行：

```bash
export PYTHONPATH="$PWD/src"
python scripts/build_library.py --workspace "$L2M_WORKSPACE" --output data/runtime/library
python scripts/thumbnails.py --workspace "$L2M_WORKSPACE" \
  --index data/runtime/library/index.json --scene "$SONIC_ROOT/gear_sonic_deploy/g1/scene_29dof.xml"
```

完整版双椅 UI 使用既有 web.json。在拥有允许使用的相同参考资产且明确要重现实验时，可以运行下面的生成命令。它会真实调用 Kimodo 两次，普通启动和网页回放不需要它。

```bash
CUDA_VISIBLE_DEVICES=0 TEXT_ENCODER_DEVICE=cpu PYTHONPATH="$PWD/src" \
  "$L2M_KIMODO_RUNNER" python scripts/chair_prototype.py \
  --workspace "$L2M_WORKSPACE" --output "$PWD/data/runtime/chair" \
  --scene "$SONIC_ROOT/gear_sonic_deploy/g1/scene_29dof.xml"
```

## 4. 测试和评价

```bash
PYTHONPATH=src python -B -m unittest discover -s tests
python evaluation/evaluate_plans.py --profile E-final-numeric \
  --source /path/to/library/converted/sonic-walking_quip_360_r_002__a428.npz \
  --scene "$SONIC_ROOT/gear_sonic_deploy/g1/scene_29dof.xml" \
  --encoder "$L2M_ENCODER_DIR" --output /path/to/new-evaluation
```

第二条使用历史固定用例，只验证 Replace 可调度。完整实际浏览器验收脚本放在 scripts，包括 `browser_demo.py`、`browser_assets.py`、`browser_library.py` 和 `browser_chair_edit.py`。运行需要 Playwright Chromium。需要单独获得历史阶段使用的原始数据和研究候选权重才可逐轮复现所有训练，`src/train_structured_nlp.py` 提供基于合成数据生成的 T0 训练入口；排布参数和选模证据见 [语言理解](02-language-understanding.md)。

`scripts/plot_results.py` 仅根据已有 evaluation 证据画图；对比记录不因重新制图而成为新实验。首次从独立发布目录读取上述路径能避免从原实现目录隐式导入项目源码。

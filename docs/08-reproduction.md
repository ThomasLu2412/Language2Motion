# 复现与资产准备

## 1. 经过验证的环境

Linux，Python 3.12，PyTorch 2.8.0+cu128，Transformers 5.1.0，NumPy 2.2.6，SciPy 1.18.1，MuJoCo 3.3.7。使用适用于系统驱动的 CUDA PyTorch wheel，之后在同一 Python 环境安装 `python -m pip install -r requirements.txt`。本项目没有验证所有 Linux、CUDA 和驱动组合。浏览器测试需要 Playwright Chromium。图表或渲染另需 Matplotlib、FFmpeg 或 imageio-ffmpeg。

## 2. 资产配置

在仓库根目录执行 `cp .env.example .env`，按[配置模板](../.env.example)填写本机路径。启动脚本从当前 shell 读取环境变量，每次新开终端后执行 `source .env`。

| 变量 | 含义 |
|---|---|
| L2M_WORKSPACE | SONIC 混合接触参考的路径根，索引中的 `Data/sonic_training_contact_v1/episodes/` 需在此路径下存在 |
| SONIC_ROOT | 对应已安装的 SONIC 工作树，包含 `gear_sonic_deploy/g1/scene_29dof.xml` 和 `g1/g1_29dof_old.xml` 及网格 |
| KIMODO_ROOT、L2M_PYTHON | Kimodo 工程以及可用的 Python 路径，缺省 Python 为其 `.venv/bin/python` |
| L2M_KIMODO_RUNNER | 可执行 worker 入口，收到 `python -B ...`。默认使用 `$KIMODO_ROOT/local_setup/run.sh`。若无该本地入口，准备模型和缓存后可用本仓的 `scripts/kimodo-runner.sh`，并按 Kimodo 环境设定 CHECKPOINT_DIR、HF_HOME，runner 使用 Kimodo 的 .venv |
| L2M_ENCODER_DIR | DistilBERT base uncased，含模型、配置和分词器 |
| L2M_T0_PATH | 默认读取 `checkpoints/structured.pt`，从 [T0 下载页](../checkpoints/README.md) 获取 |
| L2M_LIBRARY_INDEX | 验证过的动作索引，原生 CSV 转换后的 NPZ 应放在索引根的 converted/ 下 |
| L2M_CHAIR_DATA | 两椅试验的 web.json 路径，用于两种网页回放。缺省时主编辑器仍可用 |
| SCENE_VIEWER_ROOT | 缺省使用仓库内置 Three.js；覆盖时应包含 scene_recon/web/vendor/ 树 |

完整 SONIC、接触参考、未确认可重分发的原始动作、原椅子轨迹和网格不随 Git 提供。可用自己的合法资产准备并通过外部路径指向。DistilBERT 底座来自 [模型页](https://huggingface.co/distilbert/distilbert-base-uncased)。按 [Kimodo 官方项目](https://github.com/nv-tlabs/kimodo) 配置 Kimodo-G1-RP-v1 及其依赖的 Llama / LLM2Vec 权重。设备选择和 TEXT_ENCODER_DEVICE 可按本机资源配置，测试环境使用一张 CUDA GPU 和 CPU 文本编码。

若使用本仓库的 worker 入口，请在项目根目录下运行以下命令。也可把相同的配置写入本地 `.env`。它使用 Kimodo 目录下的 `.venv`。

```bash
export L2M_KIMODO_RUNNER="$PWD/scripts/kimodo-runner.sh"
export CHECKPOINT_DIR="$KIMODO_ROOT/models/checkpoints"
export HF_HOME="$KIMODO_ROOT/.cache/huggingface"
```

## 3. 动作库与双椅数据

[动作索引](../configs/motion-index.json)记录了 1,173 条动作的元数据。已有完整动作库时，直接将 `L2M_LIBRARY_INDEX` 指向对应索引。自行构建时，[转换脚本](../scripts/build_library.py)在 `$L2M_WORKSPACE/Projects/` 下查找 `HMG_plus` 和 `HMG_plus_TYwork`，并从 `Data/sonic_training_contact_v1/episodes/` 读取混合接触参考。确认原始数据和 G1 场景路径后，从仓库根目录运行以下命令。

```bash
export PYTHONPATH="$PWD/src"
python scripts/build_library.py --workspace "$L2M_WORKSPACE" --output data/runtime/library
python scripts/thumbnails.py --workspace "$L2M_WORKSPACE" \
  --index data/runtime/library/index.json --scene "$SONIC_ROOT/gear_sonic_deploy/g1/scene_29dof.xml"
```

将 `L2M_LIBRARY_INDEX` 设为生成的 `$PWD/data/runtime/library/index.json`，并同步更新本地 `.env`。

双椅页面读取 `L2M_CHAIR_DATA` 指定的 `web.json`。在拥有允许使用的相同参考资产且明确要重现实验时，可以运行下面的生成命令。它会真实调用 Kimodo 两次，普通启动和网页回放不需要它。

```bash
CUDA_VISIBLE_DEVICES=0 TEXT_ENCODER_DEVICE=cpu PYTHONPATH="$PWD/src" \
  "$L2M_KIMODO_RUNNER" python scripts/chair_prototype.py \
  --workspace "$L2M_WORKSPACE" --output "$PWD/data/runtime/chair" \
  --scene "$SONIC_ROOT/gear_sonic_deploy/g1/scene_29dof.xml"
```

生成后将 `L2M_CHAIR_DATA` 指向 `$PWD/data/runtime/chair/web.json`。

## 4. 测试和评价

```bash
PYTHONPATH=src python -B -m unittest discover -s tests
python evaluation/evaluate_plans.py --profile E-final-numeric \
  --source /path/to/library/converted/sonic-walking_quip_360_r_002__a428.npz \
  --scene "$SONIC_ROOT/gear_sonic_deploy/g1/scene_29dof.xml" \
  --encoder "$L2M_ENCODER_DIR" --output /path/to/new-evaluation
```

第一条运行单元测试。第二条用固定指令评估计划，替换操作仅检查能否分派，不调用扩散模型。请把示例中的源轨迹和输出路径改为实际路径。

[浏览器测试脚本](../scripts/)包括 `browser_demo.py`、`browser_assets.py`、`browser_library.py` 和 `browser_chair_edit.py`，需安装 Playwright Chromium。`src/train_structured_nlp.py` 提供 T0 合成数据训练入口，参数和选模过程见[语言理解](02-language-understanding.md)。复现其他候选模型需要对应的原始数据和权重。

`scripts/plot_results.py` 根据已有的 [evaluation 数据](../evaluation/)绘图。启动服务与网页操作见[使用指南](09-demo-guide.md)。

# Language2Motion

**用英文指令编辑 Unitree G1 的全身动作。** 从 1,173 条参考动作中选择一条，裁剪、调速，或让 Kimodo 重新生成指定片段。在同一个三维视口查看编辑计划、回放结果、对比历史版本。

[English](README.md) · [演示视频](assets/demos/README.md) · [快速开始](#快速开始) · [实验结果](#实验结果) · [T0 权重](checkpoints/README.md)

![G1 动作编辑器，包含时间轴、英文指令和编辑计划](assets/images/ui-main.png)

## 三个动作对照

### 举起双手，保持片刻后放下

![从左到右分别是原舞蹈、生成的举手动作和边界融合结果](assets/demos/gesture-sequence-42.gif)

左侧是原始舞蹈，中间将第 17–21 秒替换为举手动作，右侧把同一段生成结果与原动作融合。对比中间和右侧，留意双臂在片段开始和结束时如何衔接。[完整视频](assets/demos/gesture-sequence-42.mp4) · [融合方法](docs/04-generative-replacement.md)

### 改变结尾的朝向

> Change the ending so that the person stops walking and turns around.

![从左到右分别是原始行走、固定两端和自动释放终点](assets/demos/08-adaptive-ending-turn.gif)

左侧是原动作。使用相同的指令和随机种子，中间的 **Preserve both** 要求回到原始终姿，机器人转了接近一整圈。右侧的 **Auto** 保留起始姿态，允许终点改变，机器人转约半圈后朝反方向停下。[完整视频](assets/demos/08-adaptive-ending-turn.mp4) · [航向变化](assets/figures/chart-adaptive-turn.svg)

### 换一把椅子坐下

> Sit on chair B instead of chair A.

![从左到右分别是坐到青色椅子 A、只约束椅子 B 的终姿、生成连接并迁移坐下动作](assets/demos/10-chair-ab-retargeting.gif)

两把椅子固定不动。左侧是走向青色椅子 A 并坐下。中间和右侧都把目标换成相隔 0.72 米的橙色椅子 B。中间只指定目标坐姿，右侧由 Kimodo 生成走近椅子的动作，再接上平移后的原始坐下片段。独立的双椅页面根据英文指令切换**预计算轨迹**。[完整对照](assets/demos/10-chair-ab-retargeting.mp4) · [网页操作录屏](assets/demos/11-chair-language-live.mp4) · [重定位方法](docs/06-scene-retargeting.md)

## 快速开始

只想查看效果时，可以直接打开[演示视频](assets/demos/README.md)。运行编辑器需要 Linux、Python 3.12、支持 CUDA 的显卡和支持 WebGL 的浏览器。

1. 准备 [Kimodo 及文本编码器](https://github.com/nv-tlabs/kimodo)、[DistilBERT 底座](https://huggingface.co/distilbert/distilbert-base-uncased)、G1 场景与网格，以及包含轨迹文件的 SONIC 动作库。仓库中的[动作索引](configs/motion-index.json)仅包含元数据。资产路径、格式转换和可选的双椅数据见[环境配置](docs/08-reproduction.md)。
2. 进入仓库根目录，激活 Kimodo 的 Python 环境。先安装与显卡兼容的 [PyTorch](https://pytorch.org/get-started/locally/)，再安装项目依赖并下载 [T0 权重](checkpoints/README.md)。

```bash
python -m pip install -r requirements.txt
gh release download v1.0.0 --pattern structured.pt --dir checkpoints
cp .env.example .env
```

3. 修改 `.env` 中的路径，在当前终端加载配置。如果 Kimodo 目录下没有 `local_setup/run.sh`，请按环境配置说明设置 `L2M_KIMODO_RUNNER`。

```bash
source .env
bash launch.sh --gpu 0 --port 18787 --prewarm
```

打开[主编辑器](http://127.0.0.1:18787/)。配置好 `L2M_CHAIR_DATA` 后还可打开[双椅语言交互](http://127.0.0.1:18787/chair-edit.html)或[三组轨迹对照](http://127.0.0.1:18787/chair-demo.html)。远程运行请参考 [SSH 转发说明](docs/09-demo-guide.md)。

### 试一条指令

在[动作库](assets/images/ui-library.png)中选择 **Walking turn**。独立尝试每个例子前，点击 **Original**，清空选区，边界模式保持 **Auto**。想接着修改时，在 **Edited** 中选择已有版本，查看[父版本关系](assets/images/ui-version.png)。

| 英文指令 | 预期结果 |
|---|---|
| `Crop from 1 to 3 seconds.` | 保留 100 帧，帧率 50 Hz。 |
| `Speed up by 25% from 2 to 5 seconds.` | 仅将第 2–5 秒加速至 1.25 倍，整段从 455 帧缩短至 425 帧。 |
| `Have the initial 3.35 seconds become raising both hands to shoulder height and holding them there.` | 由[神经网络解析](assets/images/ui-neural-plan.png)，生成新的开头，保留与后续动作相接的终点。 |

[更多示例](docs/09-demo-guide.md) · [编辑计划](assets/images/ui-edit-plan.png) · [边界设置](assets/images/ui-boundary.png)

## 系统如何工作

1. **理解指令。** 规则先处理明确表达。遇到符合回退条件的口语改写，六层 DistilBERT 和七个预测头识别操作、参数片段及其语义关系。我们用 12,800 条合成标注指令训练预测头并微调编码器最后四层。
2. **检查计划。** 解码器将参数对应到原句中的完整表达，编辑器核对源版本、选区、时间范围和单位。
3. **编辑轨迹。** 裁剪直接提取帧，全局调速改变播放速率，局部调速只重采样指定区间。替换时，Kimodo 按保留的姿态约束生成新动作，编辑器恢复世界坐标，在需要衔接的边界使用最长 0.30 秒的融合窗口。
4. **对比版本。** 每次编辑都记录父版本。生成期间切换动作，后台结果仍会存入原动作的历史。

[系统架构](docs/01-system-overview.md) · [语言模型](docs/02-language-understanding.md) · [轨迹编辑](docs/03-motion-editing.md) · [自适应边界](docs/05-adaptive-boundaries.md)

## 实验结果

**语言理解。** 五套开发期间使用的固定回归集共 761 条。下表采用相同的 T0 + E-final 评测设置，正确处理包括正确生成计划和正确拒绝。

| 解析方式 | 正确处理 | 正确计划 | 错误计划 |
|---|---:|---:|---:|
| 纯规则 | 223 / 761 | 24 | 0 |
| 神经路径与公共校验 | 540 / 761 | 346 | 59 |
| 混合系统 | **552 / 761（72.54%）** | **358** | 58 |

混合系统共发出 416 个计划，其中 **86.06%** 正确。独立编写的指令上，有效请求的覆盖率下降。详见[独立测试与消融实验](docs/07-experiments.md)。

| 动作指标 | 改进前 | 改进后 | 降幅 |
|---|---:|---:|---:|
| 根节点线速度突变中位数 | 0.7736 m/s | 0.0642 m/s | **91.70%** |
| 关节速度突变 RMS 中位数 | 8.2785 rad/s | 0.4678 rad/s | **94.35%** |
| 与椅子 B 的最大几何穿透 | 8.03 cm | 1.82 cm | **77.3%** |
| 穿透超过 2 cm 的帧数 | 116 / 177 | 0 / 177 | 减少 116 帧 |

前两行对比 24 次生成、48 个接缝在融合前后的变化。后两行只比较上方双椅场景中的两种重定位方法。[融合窗口对照](assets/figures/chart-window-sweep.svg) · [双椅几何分析](assets/figures/chart-chair-overlap.svg) · [实验数据](evaluation/)

**适用范围。** 每条指令支持编辑一个连续区间。生成结果可能偏离语义、出现脚滑或关节越限。系统提供运动学预览，尚未验证动力学稳定性和真机执行。浏览器共享同一服务的历史记录，建议单用户使用。[局限与改进方向](docs/10-limitations.md)

## 仓库导航

- [源代码](src/)和[网页](web/)包含指令解析、轨迹编辑、生成服务及回放界面。
- [脚本](scripts/)和[测试](tests/)覆盖数据转换、实验和浏览器检查。
- [配置](configs/)、[数据格式](data/)和[权重说明](checkpoints/)介绍运行所需的输入。
- [论文](paper/)和[演示文稿](slides/)目录为后续系统论文与展示材料预留。

[项目贡献](docs/11-contributions.md)和[第三方组件说明](THIRD_PARTY.md)列出 DistilBERT、Kimodo、LLM2Vec、GEAR-SONIC、Unitree G1、MuJoCo、Three.js 和 PyTorch 在系统中的用途。

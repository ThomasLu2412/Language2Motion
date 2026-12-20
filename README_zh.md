[English](README.md) · [简体中文](README_zh.md)

# Language2Motion：基于自然语言的人形机器人运动编辑与场景交互

Language2Motion 接收英文指令并编辑 Unitree G1 参考轨迹。用户可以选择动作、裁剪、调整播放速度、用 Kimodo 替换区间，并在同一三维视口检查结果。系统提供可搜索动作库、按源动作保存的版本历史，以及双椅目标重定位演示。

![Language2Motion 主编辑器实际界面](assets/images/ui-main.png)

## 演示

| 能力 | 真实结果 |
|---|---|
| 裁剪和调速 | [编辑计划](assets/images/ui-edit-plan.png)、[动作库](assets/images/ui-library.png)、[父版本关系](assets/images/ui-version.png) |
| 生成替换 | [神经回退路径](assets/images/ui-neural-plan.png)、[举双手并放下](assets/demos/gesture-sequence-42.mp4)、[转身后挥手](assets/demos/jump-turn-wave-42.mp4)、[右手举过头顶](assets/demos/kick-hands-73.mp4) |
| 自适应端点 | [边界模式界面](assets/images/ui-boundary.png)、[结尾转身对照](assets/demos/08-adaptive-ending-turn.mp4) |
| 双椅目标重定位 | [方法对照](assets/demos/10-chair-ab-retargeting.mp4)、[语言交互实录](assets/demos/11-chair-language-live.mp4)、[网页截图](assets/images/ui-chair-b.png) |

[演示索引、种子和配置](assets/demos/README.md)。

## 主要功能

- 规则与神经混合的英文解析，自主实现 DistilBERT 七头多任务分层结构。
- 结构化编辑计划，根据当前动作、选择窗口、连续区间和量纲进行验证。
- 确定性裁剪、全局和局部调速，以及由常驻 Kimodo 执行的生成替换。
- 自适应端点、搜索动作库、父版本和异步状态管理。
- 双椅重定位原型，语言页面在固定场景中播放已经验证的两条轨迹。

## 系统架构

![系统模块和执行分支](assets/figures/architecture.svg)

英文请求先通过规则，满足条件时走神经回退和结构化解码。统一执行契约将计划交给直接编辑器或 Kimodo。生成段恢复到世界系并融合保留端点。两条路径都将结果写入历史并交给 Three.js。椅子试验单独产生预计算轨迹，由双椅页面做语言选择和回放。

## 核心方法

**语言理解。** 6 层、768 维 DistilBERT 编码文本；七个预测头负责意图、BIO、作用域、调整轴、方向、裁剪极性及可执行性。意图后验条件化 BIO，角色概率池化再参与语义关系预测。T0 使用 12,800 条合成标注训练，微调末四层。原文跨度用于绑定时间与数值，并校验生成的计划。

**时间编辑。** G1 每帧为根 XYZ、WXYZ 四元数和 29 个铰链角共 36 维。裁剪使用半开区间。全局调速修改 FPS，局部调速使用积分余弦时间映射。平移与关节角用线性插值，根姿态用 SLERP。

**动作生成。** Kimodo-G1-RP-v1 在规范化坐标系生成。系统恢复世界坐标并重采样，在需要保留的端点使用 0.30 秒 Smoothstep，$w(u)=3u^2-2u^3$。Auto 根据实际帧的外侧邻接决定约束，显式模式支持 Preserve Both、Preserve Start、Preserve End、Free Both。

**场景重定位。** 用 $T_{\mathrm{goal}}=T_B T_A^{-1}T_{\mathrm{source}}$ 迁移相对坐姿。优选原型保持既有坐下尾段的关节运动，并用 Kimodo 生成前方连接动作。

## 安装

验收环境为 Python 3.12、PyTorch 2.8.0+cu128、Transformers 5.1.0、NumPy 2.2.6、SciPy 1.18.1 和 MuJoCo 3.3.7。先安装与显卡对应的 [PyTorch](https://pytorch.org/get-started/locally/) 版本，再安装 [requirements.txt](requirements.txt)。需要既有 Kimodo 环境、DistilBERT 底座、G1 场景和网格，以及 SONIC 轨迹。Three.js 和对应许可已提供。浏览器需支持 WebGL。

在 [Release 权重说明](checkpoints/README.md) 下载自主训练七头和微调的四层参数。完整底座、Kimodo 权重、第三方数据和两椅轨迹另行配置。[复现指南](docs/08-reproduction.md) · [第三方资源条款](THIRD_PARTY.md)。

## 启动

按 [.env.example](.env.example) 设置外部资源路径。资源已准备时可执行：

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

| 页面 | 地址 |
|---|---|
| 主编辑器 | `http://127.0.0.1:18787/` |
| 双椅语言交互 | `http://127.0.0.1:18787/chair-edit.html` |
| 双椅对照 | `http://127.0.0.1:18787/chair-demo.html` |

远程环境用 `ssh -N -L 8787:127.0.0.1:18787 <host-alias>`，浏览器访问本地 8787。单独展示双椅页面可以省略预热。[现场演示指令](docs/09-demo-guide.md)。

## 示例指令

主编辑器选 **Walking turn**，每条从 Original 开始，替换使用 Auto。默认 455 帧、50 Hz。

| 页面 | 英文指令 | 条件和效果 |
|---|---|---|
| 主编辑器 | `Crop from 1 to 3 seconds.` | 无选区，输出 100 帧 |
| 主编辑器 | `Speed up by 25% from 2 to 5 seconds.` | 无选区，局部 1.25×、425 帧 |
| 主编辑器 | `Crop this section.` | 选区 1.4–3.0 秒，输出 80 帧 |
| 主编辑器 | `Replace the motion from 2 to 5 seconds with a person walks forward with both hands raised above their head.` | 无选区，规则替换，Auto 保持双端 |
| 主编辑器 | `Have the initial 3.35 seconds become raising both hands to shoulder height and holding them there.` | 无选区，神经回退，Auto 保持终点 |
| 主编辑器 | `Change the ending so that the person stops walking and turns around.` | 无选区，默认末尾 3 秒，Auto 释放终点 |
| 主编辑器 | `Replace the entire motion with a person dancing.` | Auto 双端自由，整段需满足 0.5–10 秒替换限制 |
| 双椅页 | `Sit on chair B instead of chair A.` | 从 A 开始，加载已算好的 B 轨迹 |
| 双椅页 | `Return to chair A.` | 从 B 切回原始 A 轨迹 |

## 实验结果

下表比较 **T0 + E-final** 的相同执行契约，五套固定回归共 761 条，已参与研发分析。正确处理包括正确拒绝。

| 路径 | 正确处理 | 正确计划 | 错误计划 | 正确拒绝 | 高影响错误 |
|---|---:|---:|---:|---:|---:|
| 纯规则 | 223 | 24 | 0 | 199 / 199 | 0 |
| 神经路径 | 540 | 346 | 59 | 194 / 199 | 35 |
| 混合 | 552 | 358 | 58 | 194 / 199 | 35 |

混合系统已发计划精度 **358 / 416 = 86.06%**。修改前的 40 条独立题正确处理 17 条，30 条有效请求中正确计划 7 条。同批指令在后续版本的结果按回归计。

- **融合**。24 次真实生成、48 个接缝，根线速度突变中位数 **0.7736 → 0.0642 m/s**，关节 RMS 速度突变 **8.2785 → 0.4678 rad/s**，宽邻域关节 RMS 加速度峰值 **421.44 → 42.64 rad/s²**。六种窗口共 144 组。[窗口图](assets/figures/chart-window-sweep.svg)
- **自适应边界**。13 次定向真实生成。结尾转身样例中，Auto 约转半圈，强制双端约转一圈。[航向图](assets/figures/chart-adaptive-turn.svg)
- **双椅**。目标侧移 0.72 m，B 的最大几何穿透 **8.03 → 1.82 cm**，深于 2 cm 的帧数 **116 → 0**。[穿透图](assets/figures/chart-chair-overlap.svg)
- **工程检查**。1,173 条兼容参考，其中 580 条含场景对象元数据。53 项单测、7 条主编辑器实测和 12 条双椅输入检查。[实验口径及原始数据](docs/07-experiments.md) · [数据目录](evaluation/)

## 目录

| 路径 | 内容 |
|---|---|
| [src](src/) 与 [web](web/) | 编辑算法、训练、生成服务和网页 |
| [scripts](scripts/) 与 [tests](tests/) | 转换、场景和边界验证、单测和浏览器复现 |
| [configs](configs/)、[data](data/)、[checkpoints](checkpoints/) | 元数据、数据格式、权重和资产准备 |
| [evaluation](evaluation/) 与 [docs](docs/) | 实验、算法说明、复现和答辩步骤 |
| [assets](assets/) | 实测截图、图表、视频及浏览器依赖 |
| [paper](paper/) 与 [slides](slides/) | 预留论文和答辩材料 |

## 局限性

英语表达覆盖有限，生成动作可能偏离提示词，并出现脚滑、碰撞和越限。当前系统用于运动学编辑和预览，真机和完整动力学验证尚未完成。双椅页使用已验证的预计算轨迹选择。[局限性详述](docs/10-limitations.md)

## 致谢

感谢 [DistilBERT](https://huggingface.co/distilbert/distilbert-base-uncased)、[Hugging Face Transformers](https://github.com/huggingface/transformers)、[Kimodo](https://github.com/nv-tlabs/kimodo)、[LLM2Vec](https://github.com/McGill-NLP/llm2vec)、[GEAR-SONIC](https://github.com/NVlabs/GR00T-WholeBodyControl)、[Unitree G1](https://www.unitree.com/g1)、[MuJoCo](https://github.com/google-deepmind/mujoco)、[Three.js](https://github.com/mrdoob/three.js) 和 [PyTorch](https://pytorch.org/)。[资源许可说明](THIRD_PARTY.md) · [自主贡献](docs/11-contributions.md)

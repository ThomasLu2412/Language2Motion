# Language2Motion 项目整体介绍

Language2Motion 是一个面向 Unitree G1 的运动学轨迹编辑系统。用户在浏览器里选择参考动作、输入一条英文命令，也可先在时间轴上选区。系统把命令转换成可检查的编辑计划，并在同一个 Three.js 视口播放结果。正式功能为裁剪、整段或局部调速、指定连续区间的全身动作替换。双椅演示把目标识别接到两条已验证的轨迹上，展示语言交互如何切换空间目标。

## 输入、输出与适用范围

| 对象 | 表示 |
|---|---|
| 输入轨迹 | 形状为 `[N,36]` 的 qpos 及标量 FPS。位置以米计，根旋转为 WXYZ 单位四元数，随后是按 G1 MuJoCo 名称顺序排列的 29 个铰链角，单位 rad。 |
| 用户请求 | 英文文本、当前源动作和版本标识、可选时间选区和替换端点策略。 |
| 执行计划 | 操作、输入版本、时间范围、倍率或 Kimodo 提示词、保留范围要求和边界决策。 |
| 编辑结果 | 新轨迹及版本父子关系。替换结果异步返回，三维视口读同一格式的各版本。 |

默认 Walking turn 有 455 帧，50 Hz，浏览器时长为 9.10 s，最后一帧实际采样时间为 9.08 s。最终动作库有 1,173 条验证可加载的运动，其中 13 条原生 SONIC CSV，1,160 条来自既有混合接触参考。主编辑器用于机器人全身运动学预览。外部支撑信息在索引中保留，而通用视口按 G1 和地面展示；两椅页面单独渲染两把固定椅子。

## 哪个版本用于答辩

| 版本 | 用途 |
|---|---|
| T0 + E / E-final | 历史回退和固定回归对照。E-final 增强单区间门控、方向及离散边界检查。 |
| T0 + E-final-numeric | 已冻结课程提交包，增加复合数值及明确倍率表达，同时修复异步视图抢占和并发队列。 |
| T0 + Interactive | 最终功能版，包含课程版解析、动作库、每源历史和自适应生成边界。 |
| `/chair-demo.html` 与 `/chair-edit.html` | 前者对照三条既有场景轨迹；后者用英文在 Original 和优化的 Chair B 预计算轨迹之间交互切换。 |

系统没有执行机器人动力学或真机控制。正确计划、真实生成完成、自然动作以及可物理执行分别需要不同证据。独立 40 条语言题是原 E-final 的诊断证据，最终冻结版在同一文本上的数字属于后续回归。

## 源码导航

以下位置相对仓库根目录。网页与服务由 `web/app.js` 和 `src/webapp.py` 连接。规则及门控见 `src/nlp.py`、`src/edit_decision.py`。网络见 `src/structured_nlp.py`。直接编辑见 `src/motion_ops.py` 及 `src/trajectory.py`。生成见 `src/generation.py`、`src/kimodo_worker.py`，椅子试验见 `scripts/chair_prototype.py`。

# 系统架构与端到端流程

```mermaid
flowchart LR
 UI[Three.js 网页和时间轴] -->|文本 版本 选区 边界模式| WS[Workspace.edit]
 WS --> RL[规则及请求前置检查]
 RL -->|命中| P[结构化计划]
 RL -->|允许回退| B[DistilBERT 七头]
 B --> D[偏移对齐 数值和目标解码]
 D --> P
 P --> V[执行契约与离散区间校验]
 V -->|Crop| C[直接提取 qpos]
 V -->|Retime| R[变 FPS 或时间重采样]
 V -->|Replace| K[常驻 Kimodo worker]
 K --> W[世界坐标恢复 融合 拼接]
 C --> H[按源动作保存新版本]
 R --> H
 W --> H
 H --> UI
```

## 调用关系

1. `GET /api/workspace` 返回机器人几何、初始轨迹、选区 epoch 和能力标记。`GET /api/library` 返回元数据。`GET /api/track` 加载指定源动作和版本。
2. 浏览器调用 `POST /api/edit`，服务在 `Workspace.edit` 中根据 `motion_id`、`version` 和选区标识定位输入。选区绑定轨迹版本和源历史 epoch。
3. `resolve_edit` 先做否定、多编辑、保留范围和显式选择等检查，随后尝试规则和明确的替换句式。符合回退条件时调用 `StructuredParser.predict`。
4. `validate_plan` 统一核对区间有限且有序、范围能落到实际帧、倍率为正、替换提示非空，以及文本证据和计划一致。替换再调用 `resolve_boundary` 判定锚点和外侧保留轨迹。
5. 直接操作同步返回完成轨迹。替换以任务 ID 返回 pending，网页轮询 `GET /api/jobs/<id>`。JSON 行协议把提示词、qpos、FPS、种子和保留端点传给常驻 worker。输出通过维数、有限值和锚点检查后进入该源的历史。

## 可追溯案例

Interactive 的 Chromium 神经替换演示输入以下文本。

```text
Have the initial 3.35 seconds become raising both hands to shoulder height and holding them there.
```

演示从 Walking turn 的 Original 开始，不使用选区。轨迹 455 帧、50 Hz。规则没有直接完成该改写，七头网络及结构化解码给出 `operation=replace`、`scope=[0,3.35]`、`prompt=raising both hands to shoulder height and holding them there`，实测路由为 neural。按实际离散采样，起点帧 0、右锚 168（3.36 s）。Auto 放开起点、保留右锚。30 Hz 的生成使用约 102 帧，具体样本数以验收结果的 `stats.model_frames` 为准。生成重采样到源时基，帧 168 和外部帧按已验证数组保持。输出仍为 455 帧。该案例确认语言回退、真实生成和页面显示全部连通，目标语义仍需看动作。

原始证据收在 [Interactive 浏览器摘要](../evaluation/raw/interactive-browser-seven.json)。可核对 `web/app.js`、`src/webapp.py`、`src/edit_decision.py`、`src/boundary.py`、`src/generation.py`。双椅页面走专用轻量解析与预计算轨迹回放路径，调用关系见第 7 节和第 8 节。

# 网页交互系统

主编辑器以 Three.js、OrbitControls、STLLoader 和 WebGL 加载机器人。后端解析 G1 XML，发送部件父子链接、绑定变换、铰链轴与 qpos 索引。前端逐帧插值根变换和关节；根旋转 SLERP，铰链变换围绕关节局部轴应用角度相对绑定值。时间轴、帧数、FPS 按当前版本更新。Reset view 只拟合相机；编辑与播放内容由当前源版本决定。

动作库先请求元数据，可搜索名称和分类，13 条原生 CSV 资产附缩略图。选中后按需下载一条轨迹并重新取景，清除失效选区，无需重新加载 NLP 或 Kimodo。索引来自两套 HMG 工作树和混合接触参考，关节与世界坐标经统一表示。保留配套场景与接触索引，主动作库的通用视口不全部渲染配套物体。

每个源有 Original 与带递增编号的版本。版本父编号和当前编辑依据可见，同一源可以从不同父版本分叉。服务器按最久未使用淘汰未固定的历史，最多 8 个源、每个源最多 24 次编辑，默认源和执行中的源保持驻留。选区使用 `version + epoch`，并核验起止时间。服务重启清空内存历史。多浏览器共享状态，正式演示使用单用户实例。

生成提交记录导航计数。后端一个 Kimodo 任务、零排队，重复请求复用，其他生成收到忙碌提示。模型常驻，worker 异常时任务终态可观察。生成时换动作或版本，完成结果归入提交时的动作及源版本；用户未导航时才自动播放。生成延迟统计应区分冷启动、缓存后推理、保存和网页轮询时间。

双椅回放和语言交互采用相同机器人查看器与固定场景，但走静态试验轨迹，和一般运动编辑的异步任务分开。入口为 `/`、`/chair-demo.html`、`/chair-edit.html`。源码 `web/app.js`、`web/viewer.js`、`web/chair-edit.js`、`src/webapp.py::{Workspace,Handler}`、`src/motion_library.py`。截图见 [动作库](../assets/images/ui-library.png)、[父版本](../assets/images/ui-version.png)、[双椅命令](../assets/images/ui-chair-b.png)。

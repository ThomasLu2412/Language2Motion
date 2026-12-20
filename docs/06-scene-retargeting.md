# 场景交互与椅子重定位

## 场景与空间条件

选用 SONIC 混合接触参考 `having_a_sit_normal_003__A005` 的走近并坐下片段，源帧 90–266，30 Hz，共 177 帧。接触数据的支撑位置用于放置椅子 A，演示几何用座面、靠背和腿的基本盒体构造。同形的椅子 B 相对 A 侧移 0.72 m，高度和朝向相同。两个椅子在参考和生成播放中使用同一世界变换。原始场景中的支撑面由已有数据推定，演示椅形不代表实际家具的精确扫描。

设 `T_A,T_B` 是椅子世界刚体变换，源机器人根位姿为 `T_src`。座椅相对姿态 `T_local=T_A^{-1}T_src`，新目标 `T_goal=T_B T_local`。矩阵仅作用于被迁移的根位置和旋转，机器人铰链角照用原坐姿。两种方案保持原初始 qpos，对 B 的末端目标相同。

1. **目标坐姿锚。** 将 B 的坐姿设为新末关键帧，以原起点和重定位末姿约束 Kimodo，生成整段连接与坐下。
2. **连接加坐姿尾段。** 先把走到准备坐下后的末段刚体迁移至 B，使用原起点和迁移后准备坐姿生成中间连接。将真实迁移的坐下尾段拼到连接结尾，保留尾段关节运动；连接处用同一套首尾姿态与融合逻辑。

## 运动学几何评价

`scripts/chair_prototype.py` 用 MuJoCo 的碰撞几何距离评估地面和两把固定椅子的最小间距。负距离代表几何重叠，统计每帧最接近的几何体组合；这是运动学代理，不模拟坐下承重或接触冲击。

| 方案 | B 最大几何穿透 | B 穿透超过 2 cm 的帧数 | 起点、终姿 |
|---|---:|---:|---|
| 目标坐姿锚 | 8.03 cm | 116/177 | 同源初始姿态，B 重定位坐姿 |
| 连接 + 迁移尾段 | 1.82 cm | 0/177 | 同上，末端保留源相对坐姿 |

优化方案在 B 座面本身最大约 5.6 mm 重叠，连接接缝的根线速度跳变约 0.0469 m/s，仍有小幅几何重叠。网页测试核对两条实际轨迹在三维渲染中的初始根位置相同，坐下时根位置相距约 0.72 m，椅子位置不变。

## 最终网页

`/chair-demo.html` 是三个既有试验结果的对照播放。最终 `/chair-edit.html` 以固定场景、单视口进行语言交互。`web/chair-edit.js` 从句式识别 A/B、teal/orange 和 source/target 方向，构造计划，选择已有轨迹 `original_A` 或 `connector_and_sit_B`；立即从头播放，保留 Original / Edited 对比。无法识别、目标不存在或含歧义时提示并保留当前视图。该页面的 Execution 会显示 Precomputed trajectory，运行期间不调用 Kimodo。

源码 `scripts/chair_prototype.py`、`scripts/render_chair.py`、`web/chair-edit.js`。证据 [几何报告](../evaluation/raw/chairs-geometry.json)、[真实浏览器验收](../evaluation/raw/chair-browser.json)、[两椅关键帧](../assets/figures/frames-chair-ab.png)。

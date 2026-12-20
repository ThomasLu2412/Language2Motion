# 自适应边界约束

Interactive 在执行前调用 `src/boundary.py::resolve_boundary`。先复用稳定时间量化得到闭合物理帧 `left,right`，再判断 `left>0` 与 `right<N−1`。后一条件用实际最后一帧判断，因而名义结束 9.10 s 与锚定最后样本 9.08 s 可以对应同一个边界。

| 编辑位置 | Auto 保留 | Auto 放开 |
|---|---|---|
| 内部区间 | 左右两端 | 无 |
| 从第一帧起 | 右端 | 左端 |
| 到最后一帧止 | 左端 | 右端 |
| 覆盖所有物理帧 | 无 | 左右两端 |

显式模式为 Preserve both、Preserve start、Preserve end、Free both。用户可以在没有外部保留轨迹的边缘显式固定原端点；若指定放开仍接有保留片段的端点，服务返回 boundary_conflict 并说明哪一端必须固定。生成窗口仍按现有契约限制为 0.5–10 秒的锚点跨度。

只保留终点时以原终点的平面位置和朝向建规范系，再恢复世界坐标；单端 FullBodyConstraintSet 只包含那个模型关键帧。双端自由用原生空约束，并依源起始平面参考放置生成的起始 XY；保留模型给出的根高度和相对位移，不恢复自由端的姿态。双端模式保留历史处理。前端计划同时显示请求秒数、离散样本范围和每端是否保留。显式片头/片尾由 `src/replacement_language.py` 支持；未指定时长的明确结尾命令优先用有效末端选区，缺少选区时使用最多最后 3 秒并在计划上标明。

## 定向工程验收

同一次矩阵用 Walking turn、种子 42，比较相同源、提示、区间和不同边界模式。共 13 次真实生成。锁定端和区间外逐值相等。端点自由只解除了原端姿态约束，不对目标动作做后验强制。

- 停步转身。Auto 结尾累计航向约 −3.26 rad，Preserve both 约 −6.26 rad；代表性的半圈与整圈对比。
- 开头双手举起。自由起点相对源关节 RMS 变化约 0.220 rad，举手目标仍不充分。
- 结尾坐下。Auto 根最低约 0.485 m，双端约束约 0.749 m；同时 Auto 有 101 帧自碰撞代理。
- 全段跳舞。自由两端关节 RMS 约 0.329/0.143 rad，有 47 帧关节越限代理。

这些是少量定向用例，不能估计通用生成语义成功率。证据见 [13 次矩阵](../evaluation/raw/adaptive-13-raw.json)、[质量记录](../evaluation/raw/adaptive-13-quality.json)、[航向数据](../evaluation/ending-turn-heading.csv) 和 [同视角关键帧](../assets/figures/frames-end-turn.png)。

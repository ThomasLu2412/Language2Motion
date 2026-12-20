# Kimodo 生成与边界融合

## 数据编码与条件生成

`src/generation.py::KimodoClient` 将替换区间的闭合离散帧通过 JSON 行协议送给常驻 `src/kimodo_worker.py`。worker 加载 NVIDIA Kimodo-G1-RP-v1、官方 G1 MuJoCo 转换器与模型自带的 LLM2Vec 文本编码器。启动比较 SONIC 和 Kimodo XML 的 29 个铰链关节名称/顺序。LLM2Vec 以 Meta-Llama-3-8B-Instruct 和两阶段 McGill 适配器为外部依赖。项目自主实现条件构造和轨迹接合。使用官方预训练扩散权重，无生成模型微调。

给定片段的首样本或保留锚，从根旋转取平面朝向角 `θ`。以该锚 XY 作为原点 `o=(x,y,0)`，用绕 Z 旋转 `R_z(θ)` 转到规范系。

```math
p_c=R_z(-\theta)(p_w-o),\qquad
Q_c=Q_z^{-1}Q_w,\qquad
p_w=R_z(\theta)p_c+o,\quad Q_w=Q_zQ_c.
```

官方转换器把片段变成语义骨架关节位置和全局旋转。FullBodyConstraintSet 在指定关键帧接收这些位置和旋转。目标英文提示词走模型的文本条件。模型按 30 Hz、60 去噪步、单样本、默认种子 42 执行，`cfg_type="separated"`，双引导权重 `[2.0,2.0]`，`post_processing=False`。源片段由 `n` 帧、FPS `f` 组成，模型帧数为 `max(2,floor(((n−1)/f)×30+0.5)+1)`。预热加载模型而不生成轨迹；网页回传 FPS 为源 FPS，而不是 30。

## 世界系输出与边界融合

输出转换回 36 维 qpos，再逆变换到世界系。在模型索引 0 到末帧间均匀取 `n` 个点，对平移和铰链做线性插值，对根四元数做 SLERP。融合使用源片段和重采样生成片段的同一时刻。双端权重由离最近锚点的距离决定：

```math
L=\max[1,\min(\operatorname{round}(0.30 f),\lfloor(n-1)/2\rfloor)],\quad
u_i=\min[1,\min(i,n-1-i)/L],\qquad
\lambda_i=3u_i^2-2u_i^3 .
```

平移和铰链用 `(1−λ)q_source+λ q_gen`。根旋转使用 `R_source exp(λ log(R_source⁻¹R_gen))`。保留端点显式回填原 qpos 消除转换误差。闭区间拼回后，外侧原帧逐值保留。一个保留端时只用这一侧距离，零保留端直接使用生成段。详见 `src/motion_ops.py::blend_boundaries` 和 `src/kimodo_worker.py::Generator.__call__`。

## 评价证据

历史 M0 为原轨迹，M1 为生成后世界重采样但未融合，M2 为融合后的成品。24 次生成各两个接缝。原边界分析的根线速度跳变中位数从 M1 的 0.7736 m/s 降至 M2 的 0.0642 m/s；关节速度 RMS 跳变从 8.2785 降至 0.4678 rad/s。宽邻域检查仍能看到融合内部峰值，且 M2 相对 M1 有 22/24 样本在固定共同近地帧上的脚滑代理上升。融合改善局部连续性，无法保证接触、关节限位和文字语义。见 [逐接缝数据](../evaluation/motion-fusion-seams.csv) 与 [边界图](../assets/figures/chart-boundary-fusion.png)。

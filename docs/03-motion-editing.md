# 动作编辑与时间映射

令 `N` 帧以频率 `f` 采样，`t_i=i/f`，时间轴长度 `T=N/f`。第 N−1 帧在 `T−1/f`。稳定量化使用与浮点 ULP 有关的接近整数吸附。裁剪采用半开区间端点；局部调速和替换采用闭合锚点。

## 裁剪

对于保留区间 `[a,b)`，取满足 `a≤t_i<b` 的样本，等价于使用 `ceil(a f):ceil(b f)` 的切片，并按稳定量化和有效帧范围处理。禁止空区间和需要拼多段的请求。原始 Walking turn 上 `Crop from 1 to 3 seconds.` 保留索引 50–149，得到 100 帧、50 Hz、2.00 s。qpos 只作截取，不做姿态拟合。

## 全局及局部调速

速度倍率 `r` 改变播放频率。整段应用 `f'=rf` 且全部 qpos 原样，时长变为 `T/r`。时长减 20% 与速度加 25% 等价；速度降到 80% 给出 `r=0.8`，速度降低 80% 给出 `r=0.2`。

局部两端帧 `l,h` 按最近帧取整。旧间隔数 `D=h−l`，新间隔数 `M=max(1,round(D/r))`。用两侧对称的余弦过渡，使映射在接缝处的速度斜率为 1。记 `w=min(M/4,D/4,f/4)`、`p=(D−w)/(M−w)`。在前半段，源坐标为：

```math
g(u)=\begin{cases}
 p u+(1-p)\left(\tfrac{u}{2}+\tfrac{w}{2\pi}\sin(\pi u/w)\right), & u<w \\
 p u+(1-p)w/2, & w\le u\le M/2 .
\end{cases}
```

后半段为 `D−g(M−u)`。对根平移和 29 个关节角线性插值，对旋转四元数使用 SLERP。两端姿态恢复为原样，再把 `[l,h]` 整体换成 `M+1` 帧，外部帧逐值保留。新时长 `(N−D+M)/f`。`Speed up by 25% from 2 to 5 seconds.` 的 `D=150`、`M=120`，输出 425 帧、50 Hz、8.50 s。超过区间采样上限或非法倍率会拒绝。

关键位置为 `src/trajectory.py::G1Trajectory`、`src/edit_contract_plus.py::{canonical_interval,frame_interval}`、`src/motion_ops.py::{sample_poses,retime_interval,replace_frames}`。已有 [36 个直接编辑记录](../evaluation/raw/direct-edits-36.json) 和 [历史评测资料](../evaluation/) 可直接绘制时间和姿态变化。

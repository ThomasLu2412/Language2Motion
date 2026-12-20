# 使用动作编辑器

## 启动与访问

按[环境配置](08-reproduction.md)准备依赖和资源，在仓库根目录加载已填写的配置。根据可用显卡修改 `--gpu`。

```bash
source .env
bash launch.sh --gpu 0 --port 18787 --prewarm
```

`--prewarm` 会在启动时加载 Kimodo。只看双椅回放可以省略这个选项，仍需满足启动脚本的资源检查，并设置 `L2M_CHAIR_DATA`。

本机运行时，直接打开 [18787 端口](http://127.0.0.1:18787/)。如果服务在远程服务器上，在本机另开终端，把 `YOUR_SSH_HOST_ALIAS` 换成服务器的 SSH 别名并保持连接。

```bash
ssh -N -L 8787:127.0.0.1:18787 YOUR_SSH_HOST_ALIAS
```

| 页面 | SSH 转发后的地址 |
|---|---|
| 主编辑器 | http://127.0.0.1:8787/ |
| 双椅语言交互 | http://127.0.0.1:8787/chair-edit.html |
| 双椅对照回放 | http://127.0.0.1:8787/chair-demo.html |

使用云平台的认证端口代理时，将同一来源的请求转发至服务器 `127.0.0.1:18787`。如果平台增加了 URL 前缀，代理转发时应去掉该前缀，并保留 JS、CSS、`/vendor/`、`/robot/` 和 `/api/` 的路径映射。

## 从原动作开始，或接着现有版本编辑

1. 点击 **Motion editor** 旁的动作名称，在[动作库](../assets/images/ui-library.png)里搜索 **Walking turn**，选择 455 帧、50 Hz 的原生动作。
2. 想从头编辑，点击 **Original**。想继续修改，在 **Edited** 中选中已有版本。提交前看右侧的 **Editing**，它标明本次编辑的依据。新版本按创建顺序编号，从 Original 提交也会得到下一个编号。[查看版本示例](../assets/images/ui-version.png)
3. 每次编辑一个连续区间。可以在指令中写时间，也可以设置 **Start** 和 **End** 后使用选区指令。换版本后需要重新设置选区。
4. 点击 **Apply edit**，查看计划并播放。生成期间可以切换动作或版本，完成后到提交时的源动作下查看结果。**Reset view** 只复位相机。

## 可复制的英文指令

下表每一行都从 **Walking turn → Original** 开始。除选区示例外，先点 **Clear selection**，替换时保持 **Auto**。

| 操作 | 英文指令 | 预期结果 |
|---|---|---|
| 裁剪 | `Crop from 1 to 3 seconds.` | 保留 100 帧，共 2.00 秒 |
| 局部调速 | `Speed up by 25% from 2 to 5 seconds.` | 局部 1.25 倍，输出 425 帧，共 8.50 秒 |
| 选区裁剪 | `Crop this section.` | 先选 1.4–3.0 秒，输出 80 帧 |
| 中段替换 | `Replace the motion from 2 to 5 seconds with a person walks forward with both hands raised above their head.` | 规则解析，固定两端，输出 455 帧 |
| 开头替换 | `Have the initial 3.35 seconds become raising both hands to shoulder height and holding them there.` | 神经解析，固定第 168 帧，起点自由 |
| 结尾替换 | `Change the ending so that the person stops walking and turns around.` | 默认最后 3 秒，终点自由。可切换 Preserve both 对比 |
| 全段替换 | `Replace the entire motion with a person dancing.` | 起点和终点均可自由变化，替换时长须在 0.5–10 秒内 |
| 非连续请求 | `Export the first 2 seconds and the last 3 seconds in one clip.` | 拒绝执行，保留原版本 |

## 切换椅子

打开 `/chair-edit.html`，查看机器人走向青色椅子 A 并坐下。输入第一句，点击 **Apply edit**，再用 **Original** 和 **Edited** 对比。输入第二句可回到 A。

```text
Sit on chair B instead of chair A.
Return to chair A.
```

该页面从固定场景中选择预计算轨迹，不调用 Kimodo。还可尝试 `Walk to chair B and sit down.`、`Sit on the orange chair.` 和 `Sit on the teal chair.`。打开 `/chair-demo.html` 可比较两种坐姿重定位方案。

## 常见问题

- **页面打不开。** 核对启动日志中的端口。SSH 转发示例中的 8787 是本机端口，18787 是远程服务端口。
- **看不到机器人。** 检查浏览器的 WebGL 支持、网格路径和 Three.js 静态文件。尝试 **Reset view**。
- **生成中或忙碌。** 每个实例同时处理一个生成任务，首次加载可能较慢。请等当前任务完成后再提交其他替换。
- **历史记录消失。** 服务重启会清空历史。每个实例最多保留 8 个源动作，每个源最多保留 24 个编辑版本，多个浏览器共享该实例。

[视频索引](../assets/demos/README.md) · [浏览器测试记录](../evaluation/raw/interactive-browser-seven.json) · [边界实验](../evaluation/raw/adaptive-13-raw.json) · [双椅测试](../evaluation/raw/chair-browser.json)

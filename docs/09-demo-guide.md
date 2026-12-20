# Language2Motion 最终现场演示

## 1. 启动与访问

先按[复现指南](08-reproduction.md)设置外部模型与场景路径和下载 T0。

从此仓库根目录运行，GPU 编号以 `nvidia-smi -L` 显示及空闲卡为准。一般替换展示前启用预热。

```bash
bash launch.sh --gpu 0 --port 18787 --prewarm
```

若单独演示双椅页面，省略 `--prewarm`。如果已有服务占用 18787，使用另一个端口并同步修改 SSH 转发。重启服务会清空该实例内存中的编辑历史。

在本机另开终端，把别名替换成实际 SSH 配置名：

```bash
ssh -N -L 8787:127.0.0.1:18787 YOUR_SSH_HOST_ALIAS
```

| 页面 | 本地转发后的地址 |
|---|---|
| 主编辑器 | http://127.0.0.1:8787/ |
| 双椅自然语言交互 | http://127.0.0.1:8787/chair-edit.html |
| 双椅几何对照回放 | http://127.0.0.1:8787/chair-demo.html |

云端代理可使用平台已有的认证端口代理，将同一浏览器来源的请求转到服务器 `127.0.0.1:18787`。保留 JS、CSS、`/vendor/`、`/robot/` 和 `/api/` 的路径映射。代理有 URL 前缀时由代理去掉前缀后再转发给应用。其前缀和地址因平台而异，以该工作区已经配置的代理入口为准。当前归档验证了真实 Chromium 经服务回环的访问，未假定一条可公开的代理 URL。SSH 和代理使用其一即可。

## 2. 可以复制的英文指令

先在 Motion Library 搜索 **Walking turn**，选原生非镜像项。除双椅外，下列结果均基于它的 455 帧、50 Hz Original。每项之间点击 Original，并清除旧选区，除特别说明外。

| 展示 | 英文指令 | 起点 / 选区 / Boundary | 验收或预期 |
|---|---|---|---|
| Crop | `Crop from 1 to 3 seconds.` | Original，不设选区，边界无关 | Rule；保留 100 帧、2.00 秒 |
| Retime | `Speed up by 25% from 2 to 5 seconds.` | Original，不设选区，边界无关 | Rule；局部 1.25×，425 帧、8.50 秒 |
| 选区 | `Crop this section.` | Original，设置 1.4–3.0 秒，边界无关 | Rule；80 帧、1.60 秒 |
| Replace | `Replace the motion from 2 to 5 seconds with a person walks forward with both hands raised above their head.` | Original，不设选区，Auto | Rule；内部双端保留，结果仍 455 帧 |
| Neural fallback | `Have the initial 3.35 seconds become raising both hands to shoulder height and holding them there.` | Original，不设选区，Auto | Neural；0–3.35 秒，采样帧 [0,168]，仅保留终点；455 帧 |
| Adaptive boundary | `Change the ending so that the person stops walking and turns around.` | Original，不设选区，Auto；可用 Preserve both 对照 | 默认末尾 3 秒，起点保留、终点自由；矩阵用种子 42 已生成，参考视频展示自由终点约半圈 |
| 错误保护 | `Export the first 2 seconds and the last 3 seconds in one clip.` | Original，不设选区 | 拒绝非连续区间 |

**椅子演示不使用动作库、选区或边界选项。** 打开 `/chair-edit.html` 时在 Original 观看机器人去青色椅子，输入以下第一句再点 Apply edit。用 Original / Edited 对比，输入第二句返回 A。计划显示 0.72 m 空间位移、Connection + seated motion 和 Precomputed trajectory。

```text
Sit on chair B instead of chair A.
Return to chair A.
```

其他通过浏览器验收的指令包括 `Walk to chair B and sit down.`、`Sit on the orange chair.`、`Sit on the teal chair.`。从历史保留的 B 轨迹回放已有生成，不调用 Kimodo。

## 3. 恢复与演示备用

- SSH 已连接但页面不通时，核对远端 18787、映射本地 8787、服务启动提示和代理来源；换区分明确的临时端口再同步修改两端映射。
- WebGL 模型未出现时，用支持 WebGL 的桌面 Chromium，检查模型网格和 Three.js 资源 URL；避免浏览器阻止硬件加速。Reset view 恢复相机，Original 恢复输入轨迹。
- Kimodo 等待较久时先检查终端加载及单卡状态。正在生成时同实例不接收另一项生成。冷加载与缓存后的真实耗时差异较大。
- 动作库选区失效时回 Original 后重新设定区间。错误条件则按提示输入明确的一段。
- 现场条件有限时使用 [视频索引](../assets/demos/README.md) 的替换动作、Auto 转身和双椅录屏。必要时使用保留的课程提交版，不用它代替新版动作库和两椅页面。

[最终七条实测](../evaluation/raw/interactive-browser-seven.json) · [边界矩阵](../evaluation/raw/adaptive-13-raw.json) · [双椅实测](../evaluation/raw/chair-browser.json)

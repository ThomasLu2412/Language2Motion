# 自然语言理解网络

## 数据和标注

T0 使用 12,800 条英文合成训练命令和 420 条开发命令。实际训练记录和评测 JSON 的规模一致。训练集合由 9,600 条结构化生成和 3,200 条旧基础命令混合。结构化生成通过时间窗、数值、调速方向、保留或删除边、替换目标及拒绝文本模板组合，并带字符级论元跨度。开发集生成种子 21941，训练池种子 24071，旧生成部分用种子加一。训练及开发生成用规范化文本排除已知测试原句和开发重合；模板近义关系仍可能共享。标注包含操作意图、时间与论元、作用范围、变化轴、方向、裁剪极性、可执行性。拒绝样本标记缺失或不可执行，非适用监督以忽略索引处理。实现见 `src/structured_nlp_data.py`、`src/nlp_training_data.py`、`src/train_structured_nlp.py`。

T1/T2 后续语义数据实验保持 12,800 条和三种子 19/37/71，开发集改为 432 条，另设 216 条冻结的自编句式对照。T2 在同层重采样保留约束。R0/R1 使用同文本上的七头训练对照与辅助谓词—论元图，旧模板无可靠锚点的图监督关闭。R2 是关系感知解码及否决对照。上述研究运行用于分析取舍，最终使用 T0。不同阶段的验证分母和评估器不能混作同一曲线。

## 输入和网络

DistilBERT 底座读取 WordPiece、attention mask 和字符 offset；推理输入上限 72 token。编码器有 6 层、隐藏维度 768、12 个注意力头。含完整编码器的参数数为 66,362,880；T0 自主头为 1,107,234 参数，另外在训练中微调末四层。令首 token 表示为 `h_cls`，每头 MLP 都是 Linear → 128 维 → GELU → Dropout(0.1) → Linear。意图后验对 32 维可训练意图向量做软加权：

```math
c=\operatorname{softmax}(z_{intent})E,\qquad
z_{BIO,i}=\operatorname{MLP}_{BIO}([h_i;c]).
```

BIO 角色为 start、end、length、amount、target、keep，共 O 加 12 个 B/I 标签。取该角色 B/I 概率和 `p_i`，对非特殊 token 做归一化软池化 `Σ mask_i p_i h_i / max(Σ mask_i p_i,10⁻⁶)`。作用域及裁剪极性使用时间池化，变化轴与方向使用 amount 池化，输入维度 `768+768+32=1568`。可执行性头直接读取 768 维首 token。

| 头 | 维度 | 标签 |
|---|---:|---|
| 意图 | 768→4 | crop、retime、replace、other |
| BIO | 800→13 | 时间、数值、动作目标、外部保留的角色跨度 |
| 作用域 | 1568→7 | absolute、prefix、suffix、whole、selection、before、after |
| 变化轴 | 1568→3 | speed、duration、factor |
| 调整方向 | 1568→2 | increase、decrease |
| 裁剪极性 | 1568→2 | 保留描述集合或删除后取补集 |
| 可执行性 | 768→3 | ready、incomplete、other |

## 训练与解码

```math
L=L_{intent}+1.9L_{BIO}+L_{scope}+L_{axis}+1.1L_{dir}+0.9L_{polarity}+1.25L_{actionability}.
```

各项使用交叉熵；BIO 的 O 权重为 0.39，其余标签权重为 1，忽略无监督位置。先冻结编码器训练七头，batch 112、头学习率 0.00135；再从冻结头最佳权重出发分别比较末 2/4 层，batch 56、头学习率 0.00033、编码器学习率 0.000035。AdamW 权重衰减 0.01，头梯度范数上限 3.0，模型训练种子 19。训练脚本默认冻结 11 轮、微调 5 轮，逐轮记录见 [训练曲线数据](../evaluation/nlp-training-curves.csv)。按 `correct−1.25×incorrect_plan` 选择，末四层方案在第 3 轮达到最佳结果。选中开发点为 349/420、18 个错误计划，可执行性阈值 0.65、置信下限 0.75。每轮日志先用固定阈值，选中检查点再网格校准，所以第 3 轮日志的 355/420 与最终校准分数口径不同。

推理时偏移对齐到原文字词，数值候选按角色评分和组合唯一性约束绑定，提示词用连续跨度。调速按速度/时长量纲换算，`E-final-numeric` 的数值规则补充完整复合时间候选与明确的 `to`、`by` 语法。置信不足或作用域冲突会在解码或契约处拒绝。DistilBERT 只处理允许回退的请求；B 组神经路径评测仍用公共校验与后处理。T0 训练日志未记录损失，T1/T2 有真实逐轮数据，不能用 T1/T2 代替 T0 损失。

历史关系监督以 T2 语料行号对齐，七头标签不变。5,402 条来自可追溯的语义模板，旧混合模板 7,398 条关闭关系监督。关系图从显式谓词指向起点、终点、幅度或目标，用边表示裁剪极性、速度方向和保留约束。R0 的辅助权重为 0，R1 为 0.20，另有 0.50 的试验性对比。有效的谓词与关系边使用掩码交叉熵，与原七头目标联合。此部分代码、数据和权重选择是历史方案，不属于当前在线 T0 结构。

源码见 `src/hierarchical_nlp.py`、`src/structured_nlp.py`、`src/train_hierarchical_nlp.py`、`src/train_structured_nlp.py`、`src/semantic_corpus.py`、`src/train_semantic_nlp.py`、`src/relation_corpus.py`、`src/train_relation_nlp.py`。记录见 [逐轮数据](../evaluation/nlp-training-curves.csv)、[T0 微调对照](../evaluation/raw/t0-finetuning.json) 和 [关系对照](../evaluation/raw/relation-summary.json)。

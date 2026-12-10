# V2 长镜头条件对照与小规模训练

**训练后的新方向误差仍高于组合调整版。维持原有线上服务。** 本轮没有更换 8781 或 8782 的模型。代码和报告写在独立目录。

[定向训练报告](../../runs/v2-atlas-factor-20261209/report.html) · [四组开关对照](../../runs/v2-atlas-factor-20261209/factors.html) · [复查与运行命令](../../runs/v2-atlas-factor-20261209/commands.txt)

## 复查顺序

1. 阅读 [PLAN.md](../../runs/v2-atlas-factor-20261209/PLAN.md)。[experiment.py](experiment.py) 复用上轮干净缓存和组合调整的无损输出。对两者各重跑白天左摇并逐值核对。只关旧转头修正与只限制历史区域分别实跑。每个案例同输入、同噪声、同机位。这里的历史区域限制在每四帧合并后，按新方向占比乘到历史修正上。
2. [metrics.py](metrics.py) 在不同配置共同有效像素上对齐比较。候选与对照各自计算双向光流。角点跟踪独立估计累计视角。每个案例 60 对相邻帧，不能用缺失数据判为通过。[decide.py](decide.py) 只在原四案选择一个候选。反方向四案仅作复查。
3. [prepare.py](prepare.py) 按曝光时间重取单相机前视历史和过去 CAN。训练标签和评测参照来自同一截止时刻的原始宽画幅。宽图从未进入模型条件。完整行程清单见 [inputs/manifest.json](../../runs/v2-atlas-factor-20261209/inputs/manifest.json)。
4. 按 [ADAPT.md](../../runs/v2-atlas-factor-20261209/ADAPT.md) 生成监督。[labels.py](labels.py) 只允许六个训练来源。无参照位置只在标签编码时延拓画幅边界。整组四帧的每个 16 × 16 像素格须落在原图内缩 16 像素的范围才计入训练损失。Wan 的空间感受野可能跨过此边界。
5. [align.py](align.py) 在同中心摇镜时将截止特征按目标射线反查到前视网格。按支持度聚合四个内部时刻。原始相机射线、总角度和焦距不变。带平移的相机直接拒绝此映射。[train.py](train.py) 冻结旧模型，训练新增的小网络。训练使用 16 个压缩帧的完整因果序列，推理保留上游 32 个位置的表并使用其中 16 个。
6. [validate.py](validate.py) 用固定第 24 步权重做三组对照。此脚本只从五个历史字段生成模型输入。使用独立的 InferenceHead 转发旧读取器。原始宽图由 [wide_eval.py](wide_eval.py) 读取，模型输出先封存再评分。全部指标由 [assessment.py](assessment.py) 汇总。
7. [verify_train.py](verify_train.py) 在 CPU 严格加载两次检查点，复核优化器和源数据。独立的投影实现抽查 12 组标签的第 1、24、37、60 帧。[media.py](media.py) 从无损结果生成无声视频。视频不参与评分。

## 数据流

```mermaid
flowchart TD
    A[前视历史 16 帧和过去车速] --> F[冻结的 Depth Pro 2]
    F --> S[冻结的当前起点]
    F --> B[历史读取器和跨帧细节]
    F --> C[截止视觉特征]
    R[完整 30 度相机路径] --> D[按机位采样与有效性标记]
    C --> D
    R --> T[相机射线]
    D --> M[冻结的 MiniWorld 和新增条件修正]
    B --> M
    T --> M
    S --> M
    N[噪声] --> M
    M --> W[Wan 解码后输出 61 张完整图像]
    O[截止原始宽图] --> L[训练日的可见区标签]
    M --> G[只计算第一步速度损失]
    L --> G
    G --> U[只更新新增的 124736 个参数]
    O --> P[验证日的独立可见区参照]
    P --> Q[评分]
    W --> Q
```

图 1　注意宽图的两条去向。它只给训练损失或独立评分提供参照。生成时没有拼接、补贴或锐化实拍像素。

## 复现边界

容器、MiniWorld 上游、旧实验中的读取器和权重均为项目内的外部依赖。见 [run.sh](run.sh)、[模型清单](../../runs/v2-atlas-factor-20261209/training/environment.json)和[训练配置](../../runs/v2-atlas-factor-20261209/training/config.json)。运行脚本只给本轮实验目录写权限。已有数据和检查点不移动。实验目录含派生道路图像，请按原数据许可保存在本机。

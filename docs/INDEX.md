# 文档地图

按版本分组，**文件仍在原位**（原因见 [`VERSIONS.md`](../VERSIONS.md) 第二节）。机器可读版本在 `versions/registry.json` 的 `documents` 字段，用 `python3 -B scripts/check_versions.py` 校验是否有遗漏。

## V1

| 文件 | 内容 |
|---|---|
| [`V1/README.md`](../V1/README.md) | V1 入口说明 |
| [`V1/docs/`](../V1/docs/) | V1 内部文档族 |
| [`Depth-Pro-2-多相机轨迹预测网络设计.html`](Depth-Pro-2-多相机轨迹预测网络设计.html) | 六相机接口下的网络设计 |
| [`Depth-Pro-2-轨迹网络结构.svg`](Depth-Pro-2-轨迹网络结构.svg) | 结构图 |
| [`NavDP-适配.md`](NavDP-适配.md) | NavDP 上游适配与差异 |
| [`前视图与参考深度.png`](前视图与参考深度.png) | 前视输入与参考深度样例 |
| [`uve-dinov3-six-views.png`](uve-dinov3-six-views.png) | 六视图 UVE 特征 |

## MiniWorld 单相机支线

V1 时期建立，被 V2 的在线生成链路继承。

| 文件 | 内容 |
|---|---|
| [`miniworld-single-camera.md`](miniworld-single-camera.md) | 单相机接口、标定与预处理 |
| [`miniworld-expanded-experiment.md`](miniworld-expanded-experiment.md) | 224 窗、1,000 步扩大实验 |
| [`miniworld-online-verification.md`](miniworld-online-verification.md) | 在线链路核验 |
| [`miniworld-sealed-test-cache-release.md`](miniworld-sealed-test-cache-release.md) | 封存测试缓存的 JSON 契约 |
| [`DepthPro2-UVE与MiniWorld结构详解.html`](DepthPro2-UVE与MiniWorld结构详解.html) | 编码器与扩散模型的结构详解 |
| [`figures/miniworld-uve-block.svg`](figures/miniworld-uve-block.svg) · [`figures/miniworld-uve-dataflow.svg`](figures/miniworld-uve-dataflow.svg) | 块结构与数据流 |

## V2

| 文件 | 内容 |
|---|---|
| [`V2/README.md`](../V2/README.md) | V2 入口说明 |
| [`V2/evaluation-plan.md`](../V2/evaluation-plan.md) | 评估口径 |
| [`V2/architecture.svg`](../V2/architecture.svg) | 架构图 |
| [`V2/atlas_views/README.md`](../V2/atlas_views/README.md) | 在线链路、端口与运行方式 |
| [`V2-设计方案.md`](V2-设计方案.md) | 设计方案与数据范围 |
| [`V2-已验证的改进.md`](V2-已验证的改进.md) | 逐项结果台账（含失败项） |
| [`V2-网络结构详解.html`](V2-网络结构详解.html) | 通俗图文版网络说明 |
| [`V1-V2-结构与时延对照.html`](V1-V2-结构与时延对照.html) | 两代结构并排、"0.8 秒"口径辨析、时延账目与编译暖机的坑 |
| [`V2-在线配置.html`](V2-在线配置.html) | 当前在线配置快照：4 帧历史 / 8 帧未来、端口、权重、采样与解码参数、编译开关、实测时延与接口约束 |
| [`本轮工作记录.html`](本轮工作记录.html) | 本轮工作总结：延时 9.30 → 5.61 秒、短时域 0.84 秒、服务端两处修复、训练数据盘点与建议 |

## V3

| 文件 | 内容 |
|---|---|
| [后四帧车辆运动与遮挡恢复](../V3/late/README.md) | 比较 stable 与新版的 47 窗、车辆召回和新露出区域 |
| [遮挡与三维车辆运动](../V3/occlusion/README.md) | 比较 smooth、stable 与本轮候选 |
| [大右转复核计划](../V3/occlusion/PLAN.md) | 末帧车辆、连续性、颜色与边缘要求 |
| [末帧验收口径](../V3/late/PLAN.md) | 固定大右转末帧和后四帧门槛 |
| [连续车辆跟踪与提速](../V3/continuity/README.md) | 核验冻结驾驶的 47 窗、转角、车辆漏检与推理耗时 |
| [连续跟踪验收](../V3/continuity/PLAN.md) | 固定原版、门槛与验证范围 |
| [转弯与车辆记忆](../V3/visibility/README.md) | 对照 47 个窗口，核验画质、跟随角度、车辆和耗时 |
| [评估口径](../V3/visibility/PLAN.md) | 核对相机输入、运动外推与检测框 |
| [补充对照](../V3/visibility/CONTROLS.md) | 分开验证车辆运动、外观与特征保留分数 |

## 共用

| 文件 | 内容 |
|---|---|
| [`../AGENTS.md`](../AGENTS.md) | 项目约定：数据接口、评估口径、出处纪律 |
| [`../README.md`](../README.md) | 仓库总览 |
| [`DGX-SPARK.md`](DGX-SPARK.md) | DGX Spark 机器、容器与运行环境 |
| [`资料来源.md`](资料来源.md) | Tesla 发布内容、论文、上游仓库的出处核对 |
| [`FSD-V15-技术架构图解.html`](FSD-V15-技术架构图解.html) | Tesla FSD v15 设计图解 |
| [`DepthPro2/文章.md`](DepthPro2/文章.md) · [`DepthPro2/Depth Pro 2 - 2611.26603.pdf`](DepthPro2/Depth%20Pro%202%20-%202611.26603.pdf) | Depth Pro 2 论文笔记与原件 |

## 实验记录

`runs/` 下 63 个目录，按版本和主题登记在 `versions/registry.json` 的 `experiments` 字段，用 `python3 -B scripts/check_versions.py --list` 查看统计。`runs/` 不进版本控制。

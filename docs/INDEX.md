# 文档地图

按版本分组，**文件仍在原位**（原因见 [`VERSIONS.md`](../VERSIONS.md) 第二节）。机器可读版本在 `versions/registry.json` 的 `documents` 字段，用 `python3 -B scripts/check_versions.py` 校验是否有遗漏。

## 先看复现效果

[项目首页](../README.md) · [同步回放](figures/v4/replay.gif) · [末帧无损图](figures/v4/frame-08.png) · [结构](figures/v4/architecture.svg) · [画质与车辆](figures/v4/horizon.svg) · [失败案例](figures/v4/vehicles.png) · [驾驶](figures/v4/trajectories.svg) · [训练](figures/v4/training.png) · [耗时](figures/v4/timing.svg)

[47 窗数据摘录](figures/v4/results.json)和[复算脚本](../scripts/check_v4_readme.py)随 Git 仓库提供。下文指向 `runs/` 的链接仅在完整 Spark 实验包中可用。[早期实验与迁移说明](spark-early-experiments.md)保留原首页的安装与验收步骤。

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

## V4

| 入口 | 内容 |
|---|---|
| [V4 分批推理与缓存](../V4/stream/README.md) · [验收口径](../V4/stream/PLAN.md) · [同机实测](../runs/v4-stream-20261221/README.md) · [耗时图](../runs/v4-stream-20261221/timing.svg) | 47 窗逐像素相同，整段中位数降至 1.696 秒。未达实时，未上线 |
| [V4.1-A 车辆与道路诊断](../V4/diagnose/README.md) · [验收计划](../V4/diagnose/PLAN.md) · [实测](../runs/v41-diagnose-20261228/README.md) · [逐帧对照](../runs/v41-diagnose-20261228/viewer/index.html) | 先看 curve-15，再对照 47 窗的草稿、Wan、FlashRender 与实拍。离线改进，未上线 |
| [V4.1-B 运动分离](../V4/motion/README.md) · [验收计划](../V4/motion/PLAN.md) · [实测](../runs/v41b-motion-20261228/README.md) · [逐帧对照](../runs/v41b-motion-20261228/viewer/index.html) | 在原 47 窗复查 curve-14 车辆偏移与 curve-15 左侧近车。冻结驾驶，未上线 |
| [V4.1-C 三维运动与路面](../V4/parallax/README.md) · [验收口径](../V4/parallax/PLAN.md) · [实测](../runs/v41c-depth-20261230/README.md) · [逐帧对照](../runs/v41c-depth-20261230/viewer/index.html) | 对照 B 和三轮 C。按 1、2、3 查看来车、近车、小车与道路。驾驶冻结，未上线 |
| [V4 车辆恢复与加速](../V4/recover/README.md) · [本轮验收](../runs/v4-recover-20261214/README.md) · [同帧对照](../runs/v4-recover-20261214/viewer/index.html) | 横穿、刚入画车辆与转弯背景。驾驶冻结，47 窗离线验证 |
| [固定门槛](../V4/recover/PLAN.md) · [背景对照](../V4/recover/second.md) · [计时与逐值检查](../runs/v4-recover-20261214/speed.md) | 区分画面变化和等价计算加速 |
| [V4 自适应车辆保护](../V4/trace/README.md) · [自适应验收](../runs/v4-trace-20261214/README.md) · [同帧对照](../runs/v4-trace-20261214/viewer/index.html) | 末帧 7/14，开发指标通过，旧像素保护与时延未过 |
| [验收口径](../V4/trace/PLAN.md) · [目标侧修正](../V4/trace/plans2.md) · [选择规则](../V4/trace/plans3.md) | 冻结权重，追踪历史投影、Wan 往返和生成阶段的车辆 |
| [V4 分区域控制](../V4/region/README.md) · [同窗实测](../runs/v4-region-20261214/README.md) · [交互查看](../runs/v4-region-20261214/viewer/index.html) | 单独控制最后两步，跨帧车辆与地标监督 |
| [分组与验收](../V4/region/PLAN.md) · [背景地标核验](../V4/region/LANDMARKS.md) | 隔离六个内部验证窗，保留原 47 窗和旧门槛 |
| [V4 网络与训练](../V4/README.md) | 单前视历史、共享深度与特征、Wan 原始外观和目标侧控制 |
| [首轮方案](../V4/PLAN.md) · [追加诊断](../V4/LATE.md) | 固定 47 窗，单独测试条件的生效时刻 |
| [结果报告](../runs/v4-control-20261214/README.md) · [数据核验](../runs/v4-control-20261214/split.md) | 训练与回放的范围、车辆、画质、驾驶和时延 |
| [逐帧对照](../runs/v4-control-20261214/viewer/index.html) · [仅最后一步](../runs/v4-control-20261214/late-view/index.html) | 本机回放图与失败样例 |

## V3

| 文件 | 内容 |
|---|---|
| [官方 FlashRender 与 V3](../V3/official/README.md) | 对照官方重拍、相同步数的预测与 V3 后四帧试验 |
| [官方模型同帧验收计划](../V3/official/PLAN.md) | 分开评估重拍与预测，保留旧门槛 |
| [右转时的入画车辆](../V3/reentry/README.md) | 对照 daylight 与 anchor 的同帧结果和背景转角 |
| [入画车辆验收计划](../V3/reentry/PLAN.md) | 固定 47 窗和局部遮挡的检查要求 |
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

`runs/` 下的实验目录按版本和主题登记在 `versions/registry.json` 的 `experiments` 字段，用 `python3 -B scripts/check_versions.py --list` 查看统计。`runs/` 不进版本控制。

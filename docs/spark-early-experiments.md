# 早期实验与迁移指南　2026 年 12 月 1 至 4 日

> 以下存档保留早期 README 中的六相机、室内导航和安装说明。日期和任务状态均以当时为准。`runs/` 与 `weights/` 路径相对完整实验包的根目录。当前单前视模型见[项目首页](../README.md)。

本目录可以整体复制。它包含多相机轨迹预测原型、苹果和 Meta 的本地权重、六路道路样图、nuScenes 的轨迹元数据、两份中文图解，以及可直接交给 Codex 的任务单。特斯拉公开了共享视觉特征供驾驶和画面生成使用的设计；这里实现的是独立的离线研究原型。包内没有特斯拉的量产源码或权重。二维场景显示原型已完成全量图像训练与离线回放，画面质量仍不足。

版本归属（V1、MiniWorld 单相机支线、V2、共用）以及每个实验目录属于哪个版本，见 [VERSIONS.md](../VERSIONS.md)；文档按版本分组的入口见 [docs/INDEX.md](../docs/INDEX.md)。两者由 `python3 -B scripts/check_versions.py` 校验，新增实验或文档后必须登记。

> **GitHub 版本的文件范围：** 上述完整目录描述针对 Spark 本地实验包。GitHub 仓库保留代码、文档、随包样图和轨迹元数据；`.gitignore` 排除了本地环境、模型权重、`runs/` 下的训练产物和缓存，以及 `source/` 下独立克隆的上游仓库。下文指向 `runs/` 的链接对应本地实验记录，克隆 GitHub 仓库不会获得这些文件。`SHA256SUMS` 是原始完整迁移包的清单，不适用于精简后的 GitHub 检出目录。
>
> 本地上游源码版本： [NavDP](https://github.com/Sage-PhysicalAI/NavDP) 为 `bff5eb8857f50e082243fb455d312409daabc3aa`；[InternNav](https://github.com/InternRobotics/InternNav) 为 `7a5c62400ac45b313d9b709c740b64191556a242`。需要相关分支时分别克隆到 `source/NavDP`、`source/InternNav` 并检出这些提交；模型权重与完整数据需另行按来源说明准备。

2026-12-01 已在本机 NVIDIA GB10 上完成首轮 CUDA 验收，详细命令、环境和结果见 Spark 实测记录（本机 `runs/acceptance-20261201/REPORT.md`）。nuScenes 六相机数据的完整视觉训练/验证窗口仍为 0。

2026-12-02 已完成独立的 **comma2k19 单前视真实轨迹训练**：24 个训练行程、2,358 个窗口；8 个验证行程、865 个窗口；20 轮、740 次更新。最佳验证首选 ADE/FDE 为 2.216/5.242 米，同窗口过去 CAN 速度直线外推为 2.614/5.867 米。该结果使用相机原点，验证集同时用于选择检查点；不是六相机模型或 NavDP 扩散模型的训练结果。命令、检查点、数据范围和曲线见 首轮真实训练记录（本机 `runs/comma-pilot-20261202/REPORT.md`）。

随后完成了 **comma2k19 全量缓存训练任务**：遍历 2,035 个视频片段，实际有效训练窗口 175,742 个、验证窗口 34,053 个，按录制日期/完整行程隔离。从试跑最佳权重续训 43 轮后按验证平台期停止，最佳检查点为累计第 38 轮。完整验证首选 ADE/FDE 为 1.184/2.831 米，同窗口 CAN 恒速基线为 2.429/5.248 米；在原来的 865 个验证窗口上为 1.634/3.848 米。详见 全量结果（本机 `runs/comma-full-20261202/REPORT.md`） 和 任务状态及恢复方式（本机 `runs/comma-full-20261202/STATUS.md`）。

本地 NavDP 源码与 Hugging Face 数据缓存已做初步核查，见 [NavDP 参考与接口适配](../docs/NavDP-适配.md) 和 数据核查记录（本机 `runs/data-audit-20261201/REPORT.md`）。InternData-N1 的室内导航数据与 comma2k19 的单前视道路视频需要各自的数据适配，不能直接替代六相机 nuScenes 窗口。

2026-12-02 已新增并启动 **InternData-N1 / NavDP RGB-D 扩散训练分支**：全部 49 个本地缓存场景、五种相机设置，按场景固定为 39/10 训练/验证。使用八帧历史 RGB、当前深度、十步 DDPM 和三候选评分，预测未来 24 个记录动作步。七项检查、真实样本整轮训练和断点恢复均已通过；正式后台任务先准备全量数据，再自动训练与完整验证。评分是示范匹配监督，尚无原版 ESDF 安全标签；不是六相机驾驶结果。实时阶段和准确范围见 任务记录（本机 `runs/navdp-intern-full-20261202/STATUS.md`） 与 流水线状态（本机 `runs/navdp-intern-full-20261202/pipeline-status.json`）。

2026-12-03 已按用户选择接入 **Depth Pro 2-S UVE**，并启动新的串行实验队列。原 Depth Anything / NavDP 任务已保留第 221,500 步检查点后停止。新任务先用全部 175,742 个有效道路训练窗口训练 NavDP，再完成道路对照、49 个 InternData 场景重新编码、室内编码器对照及全量训练。UVE 使用官方本地权重、独立单帧 FP32 编码；第一阶段冻结 UVE。接口一致性、真实轨迹梯度、断点恢复和独立 NumPy 指标复算已通过。完整训练结果尚待生成，不能用检查阶段的误差宣称改善。详见 任务状态与限制（本机 `runs/depthpro2-uve-20261203/STATUS.md`）、实时队列（本机 `runs/depthpro2-uve-20261203/pipeline-status.json`）和实验预算（本机 `runs/depthpro2-uve-20261203/experiment-plan.json`）。

2026-12-03 已新增 **可训练的图像扩散与离线 Reality View**。图像生成与 NavDP 轨迹扩散使用独立网络，复用同一份 Depth Pro 2 特征。首版输出 64×48 像素，研究 InternData 已记录相机之间的当前视角。普通解码器、单帧扩散、时间条件扩散已完成小样本训练；当前生成画面仍模糊，不能作为可靠场景显示。全量 49 场景的数据准备和后续 CPU 训练队列已启动，原 GPU 队列保持运行。入口见 真实模型回放（本机 `runs/reality-view-20261203/replay-smoke/index.html`）、实测报告与失败案例（本机 `runs/reality-view-20261203/report-smoke/index.html`）、运行状态与恢复命令（本机 `runs/reality-view-20261203/STATUS.md`）。这项实验未实现任意车辆上方视角或未来画面预测。

2026-12-04 已完成原 Depth Pro 2/NavDP 队列、三种图像模型、正式离线回放及独立的 8×8／14×14 网格对照。两组各训练一轮、24,092 步。14×14 的全画面 PSNR 为 16.475 dB，相对 8×8 提高 0.790 dB；SSIM 从 0.2746 提高到 0.3377，10 个验证场景的均值均改善。实际画面仍有模糊和结构错误。UVE 仍冻结，未新增深度监督。授权训练预算已完成。证据见 最终网格核验与失败案例（本机 `runs/reality-grid-20261204/completion-review/index.html`）、原三模型核验（本机 `runs/reality-view-20261203/review-full-20261204/index.html`）和正式回放（本机 `runs/reality-view-20261203/replay-full/index.html`）。回放保留原时序图像模型，共 136 帧；未替换为本次单帧模型。上方按日期描述的启动记录保留为历史。

## 搬到 Spark

在源机器的目录上一级执行以下命令。将用户名、主机名和目标目录替换为自己的值；也可用移动硬盘直接复制本文件夹。

```bash
rsync -ah --partial --progress fsd-v15-dgx-spark/ USER@SPARK:~/fsd-v15-dgx-spark/
```

在 Spark 上运行下列命令。校验会读取全部文件。文件夹首次传输后、安装依赖前执行即可。

```bash
cd ~/fsd-v15-dgx-spark
sha256sum -c SHA256SUMS --quiet
```

从这个目录打开 Codex，将 [Codex 任务单](../prompts/CODEX-任务单.md) 的第一段发给它。需要手动操作时，按 [DGX Spark 环境指南](../docs/DGX-SPARK.md) 启动 NVIDIA PyTorch 容器，在容器内建立 depth 环境。依赖安装需要网络或预备好的本地软件包，所有打包的模型权重可从磁盘读取。

## 第一轮验收

以下命令在容器的包根目录执行，使用 depth 环境。先检查几何与时序，再在 GPU 上运行苹果编码器，最后运行一次真实深度监督和合成训练往返检查。

```bash
source .venvs/depth/bin/activate
python scripts/check_environment.py --profile depth --device cuda
python tests/check_geometry.py
python scripts/check_real_views.py --device cuda
python depth_bev_network.py --apple-encoder --full-size --device cuda
front=$(find samples/surround -name '*__CAM_FRONT__*.jpg' -print -quit)
python depth_bev_network.py --depth-pair "$front" samples/front_depth_m.npy --device cuda
python tests/test_trajectory_pipeline.py
```

完整尺寸的输出为 4 个时刻，每个时刻给出 3 条候选轨迹、每条含 8 个二维位置。六张附带图片属于一个场景的首个时刻。完整训练输入需要 4 个时刻共 24 张图。单图深度更新和合成样本用来检验程序；真实轨迹误差需要独立场景上的模型评估。

## 实际行程的训练与评估

先读 [数据索引与缺图清单](../data/README.md)。包内的位姿可以独立计算恒速基线。对于有视觉输入的训练，按清单补图，或者将对应版本的 nuScenes 数据根目录挂到容器内的 `/data/nuscenes`。保留原有的 `samples/CAM_*/…jpg` 层级。已有首帧的窗口补 18 张可检查图像对齐。该窗口有相机曝光晚于参考时刻，训练器会跳过它。最小的真实训练到评估示例需补 48 张图，来自两个独立场景。包内列出了[训练用 24 张](../data/first_causal_train_missing_images.txt)和[验证用 24 张](../data/first_causal_val_missing_images.txt)的精确相对路径。这两个窗口可用来核对程序流程；比较模型精度需增加独立场景。

```bash
python scripts/baseline_velocity.py --causal-only
python scripts/train_trajectory.py inventory --image-root /data/nuscenes
python scripts/train_trajectory.py train --image-root /data/nuscenes \
  --checkpoint runs/apple/trajectory.pt --apple-encoder --device cuda --epochs 1
python scripts/train_trajectory.py evaluate --image-root /data/nuscenes \
  --checkpoint runs/apple/trajectory.pt --device cuda
```

恢复训练时，在原训练命令末尾加 `--resume`。比较轻量编码器时，去掉 `--apple-encoder` 并换用独立的检查点路径。当前真实训练入口优化轨迹位置和候选选择。深度监督另有单图示例，整段数据的联合损失和占用显示训练留作后续实验。没有完整图像的窗口会计入覆盖统计，不参与训练或模型评分。

`inventory` 同时报告索引场景数、图像齐全场景数和满足曝光时间条件的齐图场景数。评估以模型分数选择的 `top1_ADE_m` / `top1_FDE_m` 为主；`oracle_minADE_m`、`oracle_FDE_at_minADE_m`、`oracle_minFDE_m` 仅用于诊断三条候选的覆盖能力。后两项分别使用最小 ADE 的候选和最小终点误差的候选，可能来自不同轨迹。运行日志和检查点保留设备、依赖、数据/代码哈希及恢复起点；检查点另存所用窗口 token 和各分支训练状态。

需要检查 GPU 上的训练/恢复链路或完整尺寸资源开销时，在容器内运行：

```bash
FSD_TEST_DEVICE=cuda .venvs/depth/bin/python tests/test_trajectory_pipeline.py
.venvs/depth/bin/python scripts/benchmark_trajectory.py --apple-encoder \
  --output runs/benchmark-apple/metrics.json
```

这两项使用合成输入，只检查执行与资源开销，不代表真实驾驶精度。耗时统计排除模型加载、JPEG 解码和主机到 GPU 的传输。

## 文件索引

| 位置 | 用途 |
| --- | --- |
| [AGENTS.md](../AGENTS.md) · [prompts/](../prompts/) | Codex 接手、训练、对照实验和验收任务 |
| [Depth Pro 2 网络设计](../docs/Depth-Pro-2-多相机轨迹预测网络设计.html) · [FSD 架构图解](../docs/FSD-V15-技术架构图解.html) | 可离线打开的中文图文报告 |
| [depth_bev_network.py](../depth_bev_network.py) | 可选苹果或轻量图像编码器、深度估计、空间投影、跨帧融合和两条输出分支 |
| [depthpro2_reference_depth.py](../depthpro2_reference_depth.py) · [samples/](../samples/) | 从像素焦距生成以米计的光轴深度；附六路照片和前视参考数组 |
| [Depth Pro 2/](../Depth%20Pro%202/) | 苹果上游源码、许可证、S/B/L/H+ 与焦距权重。论文和中文材料位于 docs/DepthPro2/ |
| [uve_reference.py](../uve_reference.py) · [uve_dinov3_demo.py](../uve_dinov3_demo.py) · weights/（本机 `weights/`） | 独立的共享视觉编码示例、Meta DINOv3 ViT-L/16 权重。切到 dino 环境后运行 `python uve_dinov3_demo.py --device cuda` |
| [scripts/](../scripts/) · [tests/](../tests/) | 环境检查、数据和训练入口、几何与训练回归测试 |
| [references/](../references/) · [资料来源](../docs/资料来源.md) | PETR 样例出处，DiffusionDriveV2 源码和已有检查点，其他相关论文与官方仓库入口 |
| [validation/](../validation/) | 打包时的验证记录。DGX Spark 自身的验收结果另存至 runs/ |

打包针对 NVIDIA/Linux。原工作区保留了 macOS 虚拟环境与 Core ML 模型；本目录采用 PyTorch 权重。上游模型的许可随文件提供。未包含容器镜像、操作系统、Codex 安装程序或完整 nuScenes 图像集。

# Depth Pro 2 + MiniWorld：单前视试跑

本实验先用一路真实前视相机，验证冻结 Depth Pro 2-S 的因果时序特征可以作为 MiniWorld 的显式空间条件，并打通短视频采样、训练与恢复。模型、数据和结果均属于独立研究原型。特斯拉公开设计只提供共享视觉特征供驾驶与画面生成使用的结构参考；这里没有特斯拉量产权重、训练数据、AI4 运行环境或量产效果复现。

当前数据任务是**以当前观测预测未来前视视频**。它与原方案中的“根据最新观测重建同一时刻的虚拟视角”不同：comma2k19 只有单路前视，不能提供同步虚拟视角真值。首轮将目标视角定义为车载前视相机自身视角；固定的相对视角参数仅表示相机安装视向不变，不表示车辆未来世界位姿不变。未来实际位姿不提供给生成器。

## 输入输出

以下尺寸使用高 256、宽 448，省略批量维度。

| 模块 | 输入 | 输出 |
| --- | --- | --- |
| 冻结 Depth Pro 2-S | 截止时间之前依次到达的 RGB `[256,448,3]`、对应图像像素焦距、相机自己的 KV 状态 | 最后一路特征 `[384,16,28]`、光轴深度 `[256,448]`、有效深度掩码、更新后的 KV 状态 |
| MiniWorld 0.5B RE10K + 新 UVE 条件层 | 当前观测的 VAE latent、截至当前的 UVE 特征、有效掩码、相对目标视角条件、待去噪 latent 与噪声等级 | latent 的流速度；积分后得到视频 latent |
| 冻结 Wan2.2 VAE | 实测 RGB 视频（编码监督时）或预测视频 latent（解码时） | latent `[48,T_lat,16,28]` 或 RGB 视频 |

9 张视频图像对应 3 个 latent 时间点：首个 latent 对应当前观测一帧，其后每个 latent 对应四帧。输出共 1 张观测重建图和 8 张未来预测图。以两个 latent 为一块时，首块包含 1 张观测加 4 张新图；这个 9 帧试跑的尾块再生成 4 张图。不能把首块或不足两个 latent 的尾块都统计成“8 张新图”。

`Depth Pro 2` 的深度和特征共享一次编码，未新增深度监督。首轮同相机条件无需跨视角重投影，深度可以保存用于检查；实际是否进入生成条件以运行配置为准。现有轨迹分支将来可以读取同一份特征，但本试跑的生成训练不自动代表驾驶头已联合训练。导出的未来轨迹是供独立驾驶评估使用的标签。

## 固定源码与改动入口

- MiniWorld 上游：[提交 e484206bbd4360ae56ed8abad51c83f2457ac092](https://github.com/zhao-yian/MiniWorld/tree/e484206bbd4360ae56ed8abad51c83f2457ac092)，本机位于 `source/MiniWorld/`。
- MiniWorld 权重来源：`zhaoyian01/MiniWorld` 的 `MiniWorld_0_5b_re10k.pt`，仓库修订 `bab41c6db7375ac97bee74b5db5b04debeb8fda9`。
- VAE 权重来源：`Wan-AI/Wan2.2-TI2V-5B` 的 `Wan2.2_VAE.pth`，仓库修订 `921dbaf3f1674a56f47e83fb80a34bac8a8f203e`。仅使用其 VAE，不把 Wan 视频生成主干称为 MiniWorld。
- [流式 UVE](../scripts/depthpro2_streaming_uve.py)：一个相机一个 unbuffered KV；特征和深度只调用一次 `encoder.encode`。场景变化、时间大间隔、尺寸或焦距变化、推理异常会重置状态；同场景逆序时间报错。窗口间重新初始化，不把验证历史混入训练状态。
- [空间条件层](../scripts/miniworld_conditioned.py)：保留原 PoseEncoder 参数，增加特征归一化和空间调制分支，最终输出投影零初始化。条件以显式张量传入普通前向、重计算和缓存前向。图像网格插值只调整分辨率，不声称完成几何重投影。
- [逐块采样器](../scripts/miniworld_sequential.py)：每块走固定步数，完成后以零噪声状态重新计算并提交 KV，再处理下一块；一次 rollout 内条件固定，新观测启动新的 rollout。它与官方异步在途块采样日程不同。
- [数据导出](../scripts/prepare_miniworld_single.py)：读取真实原始视频和元数据，继承 [既有 comma 入口](../scripts/prepare_comma_pilot.py) 的行程和日期划分。

逐块采样的正确性参考是**相同采样日程下重新计算完整历史**。不能把“与官方异步采样器输出完全相同”作为验收条件。还需独立检查积分方向、初始观测 latent 保持、CFG 同时丢弃全部条件，以及固定 latent 的整段/流式 VAE 解码一致性。当前短窗口实现不等于无限流式运行；长时间 KV 淘汰和新观测纠错是后续范围。

## 真实数据、划分与因果截止时间

数据来源为本机 comma2k19 快照 `78813c0c78c52db1443a0a4e974b5d0fc5a7534d`：

```text
主机：/home/canpan_spark_1/.cache/huggingface/hub/datasets--commaai--comma2k19/snapshots/78813c0c78c52db1443a0a4e974b5d0fc5a7534d
容器：/cache/datasets--commaai--comma2k19/snapshots/78813c0c78c52db1443a0a4e974b5d0fc5a7534d
```

原始缓存只读。脚本优先读取已解压成员，否则读取对应 ZIP 成员；只解码选中窗口需要的视频前缀，不解压全量数据。没有完整真实窗口时记录失败并非零退出，不替换成合成输入。

本次实际导出如下，全部为有图窗口：

| 划分 | 完整行程 | 选用视频片段 | 窗口 |
| --- | ---: | ---: | ---: |
| 训练 | 2 | 2 | 4 |
| 验证 | 1 | 1 | 2 |

随机种子 17。先按录制日期哈希确定划分，再按完整行程选择数据；同日期行程不能分到不同集合。选中行程为：

```text
train  b0c9d2329ad1606b|2018-08-18--18-20-55  segment 46
train  99c94dc769b5d96e|2018-11-15--01-02-09  segment 2
val    b0c9d2329ad1606b|2018-11-03--15-05-15  segment 5
```

原视频约 20 Hz，按原始帧索引 stride=2 取约 10 Hz。每窗为 9 张图、约 0.8 秒；4 张历史输入约覆盖截止时间之前 0.3 秒。当前样本截止帧为原始索引 40 或 140。窗口的历史到最后一个轨迹/视频监督时刻之间也不重叠。该小样本仅用于验机与过拟合检查，不能支持广泛的道路生成效果结论。

每个 NPZ 通过 `manifest.samples[].file` 定位，主要字段为：

| 字段 | 形状与用途 |
| --- | --- |
| `rgb` | `uint8 [9,256,448,3]`；第 0 帧为当前观测，第 1–8 帧仅作预测监督 |
| `history_rgb` | `uint8 [4,256,448,3]`；按时间顺序输入 UVE；最后一帧与 `rgb[0]` 相同 |
| `timestamp_s` / `history_timestamp_s` | 每帧 boot time，秒；来自 `global_pose/frame_times` |
| `cutoff_timestamp_s` | 当前观测的截止时间；所有历史图和 CAN 条件不得晚于此时间 |
| `raw_frame_indices` / `history_raw_frame_indices` | 对应原视频解码索引，便于复核 |
| `intrinsic` | 裁剪缩放后的 nominal EON 内参 `[3,3]` |
| `history_speed_mps` / `history_speed_timestamp_s` | 每张历史图之前最近的 CAN 速度及时间；最大陈旧时间 0.1 秒 |
| `future_xy_m` / `future_dt_s` | 8 个未来位置与实际时间间隔，仅标签；约 0.5–4 秒 |
| `can_cv_xy_m` | 使用截止时间之前 CAN 速度计算的同窗直线外推基线 |

所有采样区间内的原始帧间隔都检查在 0.025–0.075 秒范围；抽样视频间隔和轨迹标签时距另行检查。非有限值、异常速度、缺少最近历史 CAN、缺失视频帧都会拒绝窗口。时间来源是视频逐帧记录时间，原始独立快门曝光元数据不可得。

未来位置根据公开的相机 ECEF 位姿转换到**当前相机/设备原点，x 向前、y 向左，单位米**，不是车身中心。优化位姿只用于标签；没有把利用整段数据优化的未来或当前位姿混入生成条件。导航标记未知。

## nominal 相机内参与预处理

内参来自 comma2k19 官方 [camera.py](https://github.com/commaai/comma2k19/blob/4c7f1a6e1957745beadc1def0e7225f559b09a2a/utils/camera.py)，提交 `4c7f1a6e1957745beadc1def0e7225f559b09a2a`：原图宽 1164、高 874，`fx=fy=910`，`cx=582`，`cy=437`。这是公开 EON 标称配置，不能称为本行程逐帧独立标定。

处理时取 `(left,top,right,bottom)=(1,105,1163,769)` 的中心裁剪框，再等比例缩到 448×256。图像使用 PIL 双线性插值；内参同时应用包含半像素中心映射的仿射变换，得到：

```text
[[350.84337349397595,   0.0,                223.69277108433735],
 [  0.0,                350.84337349397595,127.69277108433738],
 [  0.0,                  0.0,              1.0              ]]
```

输入的视频按数据提供的图像几何使用，未新增实测畸变标定。深度虽然使用米制模型公式输出，其量值仍受标称焦距、相机模型与单目误差影响；本次未用独立激光监督验证深度精度。

## 复现数据与接口检查

执行环境为 NVIDIA PyTorch `25.11-py3` 容器，工作目录 `/work` 对应仓库。数据导出记录了 Python 3.12.3、NumPy 2.1.0、PyAV 19.0.2、Pillow 13.0.0，CPU 执行；模型运行设备和实际依赖以相应结果文件为准。

以下为本次 `manifest.json` 原样记录的命令，省略参数使用上文列出的默认值：

```bash
/work/.venvs/depth/bin/python scripts/prepare_miniworld_single.py --snapshot /cache/datasets--commaai--comma2k19/snapshots/78813c0c78c52db1443a0a4e974b5d0fc5a7534d --output runs/miniworld-single-20261207/data-pilot
```

从主机可通过现有容器执行同一入口：

```bash
docker exec -w /work fsd-miniworld-single-20261207 \
  .venvs/depth/bin/python scripts/prepare_miniworld_single.py \
  --snapshot /cache/datasets--commaai--comma2k19/snapshots/78813c0c78c52db1443a0a4e974b5d0fc5a7534d \
  --output runs/miniworld-single-20261207/data-pilot
```

输出目录必须不存在。重新运行时为 `--output` 指定新的独立实验目录，不覆盖既有数据。结果清单保存源码、原始成员和每个输出 NPZ 的 SHA-256，以及真实读入位置、窗口时间、有效/拒绝数量和环境。

接口检查命令：

```bash
docker exec -w /work fsd-miniworld-single-20261207 \
  .venvs/depth/bin/python tests/test_miniworld_single_data.py
docker exec -w /work fsd-miniworld-single-20261207 \
  .venvs/depth/bin/python tests/test_depthpro2_streaming_uve.py
docker exec -w /work fsd-miniworld-single-20261207 \
  .venvs/depth/bin/python tests/test_miniworld_conditioned.py
```

数据准备已经完成：6 个窗口、0 个失败片段，耗时 3.33 秒，只解码三个 157 帧的视频前缀；7 项数据契约检查通过。独立复核六个输出文件的哈希、形状、截止时间与 CAN 时间，通过日期/行程隔离检查；18 个原始成员哈希均与既有 comma 全量准备记录一致。产物：[数据清单](../runs/miniworld-single-20261207/data-pilot/manifest.json)。这些是数据完整性证据，不是模型精度或生成速度结果。

## 第 0、1 阶段验收范围

**第 0 阶段：验机与原权重基线。** 固定 MiniWorld、VAE 与 Depth Pro 2 版本；运行原 RE10K 权重采样，并报告首包耗时、每块耗时、实际采样步数、CFG 次数、峰值显存/内存及完整命令。上游条件数据可用于验证其原生控制接口，但不得冒充本实验无未来位姿的因果预测结果。流式 UVE 必须与独立上游参考实现对齐，并验证缓存重置。

**第 1 阶段：同相机条件调通。** UVE 和 VAE 冻结；MiniWorld 基础参数先冻结，只训练新增条件层。先在 4 个训练窗口上做有界过拟合检查，随后在另一个日期的 2 个验证窗口上检查输出。当前观测特征只从历史输入生成，在整个预测片段中保持观测截止时间不变。训练步数、学习率、采样步数和恢复起点必须由实际运行配置与检查点记录。

生成评估应单列初始观测重建和 8 张未来图；未来 PSNR/LPIPS 及具体失败画面采用相同留出窗口。VAE 重建误差与“复制当前画面到全部未来”的基线有助于判断生成器是否带来改善。延迟必须区分 UVE、条件处理、去噪、VAE 解码和完整端到端路径；0.8 秒视频跨度不自动等于 0.8 秒延迟要求已达到。

正式检查点需要保存模型结构配置、基础权重身份、新增参数、优化器状态、轮次/步数、随机状态和恢复起点。深度分支、驾驶分支、画面生成分支分别记录训练状态。该数据量不足以证明模型泛化，也没有实现六相机融合、任意俯视视角、条件均值流蒸馏或 AI4 时延复现。

## 单卡运行入口与适配差异

[运行入口](../scripts/run_miniworld_single.py) 分 `prepare`、`train`、`evaluate` 三个阶段，[加载和条件契约](../scripts/miniworld_runtime.py) 固定上游提交与权重路径。默认实验目录为 `runs/miniworld-single-20261207`；默认 seed=17、batch=1、学习率 `1e-4`、AdamW weight decay=0.01、条件层 bottleneck=64。基础 MiniWorld、VAE 和 Depth Pro 2 均冻结，只更新 474,752 个新增条件参数。

训练使用独立采样的**逐块 logit-normal 噪声时间**，同一块共享时间，首个观测 latent 固定为零噪声，目标速度为 `clean − noise`。时间经 shift=2.667 变换。此试跑损失没有复用上游保持跨块噪声单调排列的完整训练日程，也没有执行上游多卡完整训练配方；因此只能称为基于预训练 MiniWorld 的条件层适配实验。条件层训练未做 CFG 随机丢弃，正式小样本评估使用 CFG=1。

发布的 RE10K 0.5B 文件是裸 `state_dict`，没有 `ema_model`/`model` 外层或训练元数据。本地对上游 `miniworld/sample.py` 增加裸字典识别；对 `miniworld/data/re10k.py` 把 `decord` 导入移至真正读取 RE10K 视频时。后者让自定义初始图片采样不依赖未安装的 RE10K 解码器，实际读取 RE10K 仍会明确要求 `decord`。这两处是加载兼容补丁，不修改模型数学计算。当前容器已有 `flash-attn`，本次不需要增加它的可选导入补丁。

本项目加载器根据 256×448、3 个 latent 重建解析 RoPE 表；只有 `net.feat_rope.freqs_cos` 和 `net.feat_rope.freqs_sin` 允许不从检查点加载，全部可学习权重必须严格匹配。裸权重没有训练时 shift 元数据，本次显式采用上游 240×320 配方的 2.667；这是本实验选择，不冒充从权重读取的原训练参数。

实际运行容器为 `fsd-miniworld-single-20261207`，镜像标签 `nvcr.io/nvidia/pytorch:25.11-py3`，aarch64，设备 NVIDIA GB10。结果记录 Python 3.12.3、CUDA 13.0、PyTorch `2.10.0a0+b558c986e8.nv25.11`、torchvision `0.25.0a0+7a13ad0f`、einops 0.8.1、flash-attn `2.7.4.post1+25.11`、timm 1.0.31，其余数据依赖同前。Depth Pro 2 采用 FP32 并关闭 TF32；MiniWorld/VAE 路径使用 BF16 autocast，精度设置分别记录，不能混称全流程 FP32。

本地权重及 SHA-256：

| 文件 | SHA-256 |
| --- | --- |
| `Depth Pro 2/models/DepthPro2-S/model.safetensors` | `583c4d630779fd231f969c738733624963ad34bd3c29f9c64088257e3436f97c` |
| `weights/miniworld/MiniWorld_0_5b_re10k.pt` | `184c135964a212907de77a4a00e6a9e7ca6bae0eb74377ee8cd68dfca0e3fc9d` |
| `weights/miniworld/Wan2.2_VAE.pth` | `20eb789667fa5e60e7516bf509512f6cb61f01b0aa0695eadaea930c13892b36` |

以下命令在数据导出完成后依次执行。它们复现本次准备、40 步训练、从 40 步恢复到累计 100 步，以及每块 8 步采样的评估设置：

```bash
docker exec -w /work fsd-miniworld-single-20261207 \
  .venvs/depth/bin/python scripts/run_miniworld_single.py prepare

docker exec -w /work fsd-miniworld-single-20261207 \
  .venvs/depth/bin/python scripts/run_miniworld_single.py train --steps 40

docker exec -w /work fsd-miniworld-single-20261207 \
  .venvs/depth/bin/python scripts/run_miniworld_single.py train --steps 100 \
  --resume runs/miniworld-single-20261207/training/checkpoint.pt

docker exec -w /work fsd-miniworld-single-20261207 \
  .venvs/depth/bin/python scripts/run_miniworld_single.py evaluate --sampling-steps 8
```

`--steps 100` 表示累计更新到第 100 步。恢复时严格核对配置、数据和代码哈希，读取适配器及优化器状态，记录恢复起点；训练按样本轮转和 `seed+1+step` 生成每步噪声。检查点保存结构配置、步数、等效轮次、基础权重哈希、优化器与 RNG 状态。为复现实验，使用新的 `--run` 目录并先在其 `data-pilot/` 下导出同一批样本；不要重新覆盖本次缓存和报告。

评估比较原权重、训练后的 UVE 条件和复制当前帧三个模式；前两者使用相同随机种子、逐块日程、每块 8 步和 CFG=1。评估全部 2 个验证窗口，并另存 1 个训练窗口供检查。PSNR/MAE 排除首张观测图，分帧后等权平均；LPIPS-SqueezeNet 和 SSIM 由独立 CPU 脚本读取无损 RGB 另外计算。`denoise_and_decode_seconds` 只计去噪与因果 VAE 解码，排除 UVE、初始帧编码、模型加载和视频文件写入，不是摄像头到屏幕的端到端延迟。该 GPU 还运行其他任务，速度受共享资源影响。原模型先运行，首个样本包含额外预热成本，不能据此宣称 UVE 分支提高速度。

## 已完成的运行证据

[缓存索引](../runs/miniworld-single-20261207/cache/index.json) 已生成全部 6 个真实窗口。每窗 UVE 特征 `[4,384,16,28]`、视频监督 latent `[1,48,3,16,28]`；单独编码当前图得到的初始 latent 与整段编码首 latent 的最大绝对差在 6 窗上均为 0。生成条件仅重复最后一个因果 UVE 特征；未来特征和真实未来位姿没有进入条件。缓存深度未参与本次空间条件拼接，未训练深度或驾驶头。

官方采样器短验机使用 240×320、`total_len=6`、`num_steps=8`、CFG=2，输出 21 张 RGB，记录总生成耗时 9.287 秒、首块耗时 3.996 秒。见 [计时 JSONL](../runs/miniworld-single-20261207/official-smoke/throughput_timing.jsonl) 和 [样例视频](../runs/miniworld-single-20261207/official-smoke/pred/sample_0000.mp4)。这是单条短序列的运行检查，没有覆盖长序列稳态、逐块新观测或实时部署；其配置也不同于本试跑 256×448、CFG=1 的逐块评估。

这次官方短验机的实际命令如下，CFG=2 使用上游默认值：

```bash
docker exec -e PYTHONPATH=/work/source/MiniWorld -e OMP_NUM_THREADS=4 \
  fsd-miniworld-single-20261207 .venvs/depth/bin/python -m miniworld.sample \
  --dataset re10k \
  --init_image runs/miniworld-single-20261207/initial.png \
  --custom_camera_trajectory static \
  --checkpoint weights/miniworld/MiniWorld_0_5b_re10k.pt \
  --vae_checkpoint weights/miniworld/Wan2.2_VAE.pth \
  --wm_model 0.5B --total_len 6 --num_sampling_steps 8 --sample_num_videos 1 \
  --resize_h 240 --resize_w 320 --benchmark_stream_timing --save_fps 10 \
  --sample_dir runs/miniworld-single-20261207/official-smoke
```

[0→40 步训练报告](../runs/miniworld-single-20261207/training/report-0-40.json) 记录 19.32 秒训练耗时、峰值 CUDA 分配约 2.39 GiB，冻结 0.5B 基础模型，仅更新上述 474,752 个参数。这个内存量是 PyTorch CUDA 已分配峰值，不是 Spark 全机共享内存峰值。从第 40 步恢复到第 100 步的报告另存为 [report-40-100.json](../runs/miniworld-single-20261207/training/report-40-100.json)，累计更新耗时 48.27 秒。恢复前后的六个固定噪声损失逐项完全相同。训练流速度损失不能代替未来 RGB 画质或驾驶能力指标。

## 最终试跑结果：100 步条件层微调

以下只统计独立验证行程的 2 个窗口、16 张未来图像，排除作为观测的首图。它们属于固定 100 步预算的调通实验，尚未完成充分过拟合验证、大规模训练或证明泛化。

| 方法 | PSNR / dB ↑ | SSIM ↑ | LPIPS-SqueezeNet ↓ |
|---|---:|---:|---:|
| 重复当前图 | 16.475 | 0.68593 | 0.14029 |
| MiniWorld 原权重 | 16.311 | 0.66236 | 0.15962 |
| MiniWorld + UVE 条件 | 16.780 | 0.66506 | 0.16620 |

UVE 相对原权重提高了像素指标，但感知距离变差；复制当前图仍有更好的 SSIM 和 LPIPS。结论是链路可训练、可生成，尚不能认定 UVE 提升了整体预测质量。数据量、静态参考条件和缺少运动条件需要继续验证；这轮不包含动作可控预测、虚拟视角、驾驶头训练或联合规划。

8 步逐块采样在两个验证窗口上平均用 2.492 秒生成后续 0.8 秒视频，约 3.21 FPS；峰值 CUDA 已分配内存约 8.03 GiB。其中流式 VAE 解码合计约 1.16 秒，单独减少去噪步数不足以解决全部时延。目前未达到这组 10 Hz 数据的实时目标，也不能外推到 AI4。

指标出处：[像素和时延报告](../runs/miniworld-single-20261207/evaluation-8steps/report.json)、[独立感知指标](../runs/miniworld-single-20261207/evaluation-8steps/perceptual.json)。[首个验证窗口对照图](../runs/miniworld-single-20261207/evaluation-8steps/d30b1e6d7e596009-000-comparison.jpg) 从上到下是真值、重复当前图、原权重、加 UVE；列为 0、0.4、0.8 秒。无损帧以 `*-frames.npz` 保存，MP4 只用于观看。

独立感知评估命令：

```bash
docker exec fsd-miniworld-single-20261207 .venvs/depth/bin/python \
  scripts/measure_miniworld_perceptual.py \
  --evaluation runs/miniworld-single-20261207/evaluation-8steps \
  --manifest runs/miniworld-single-20261207/data-pilot/manifest.json \
  --threads 2 --batch-size 4
```

## 数值验证与保留证据

19 项 CPU 检查通过：单相机数据 7 项、条件层与采样器 7 项、流式 UVE 5 项。真实 GB10 核对中，UVE 特征与官方缓存路径的最大绝对差为 0；深度与官方流式路径在约定容差内一致。完整视频与单图的首 latent 在六个窗口上均完全一致。

[最终实际模型检查](../runs/miniworld-single-20261207/verification/actual-model-cache.json) 使用最终 100 步检查点：新增分支零初始化时与原模型逐位一致；同一噪声和两步日程下，缓存采样对完整前缀重算的最大 latent 差为 0.04297、RMS 为 0.00339，符合这次 BF16 检查的 0.1 最大差阈值，观测 seed 和调用者输入保持不变。这是有限窗口数值核对，不是两个不同采样日程输出相同的声明。

首次检查发现 FP32 有效掩码把 BF16 调制量提升为 FP32，改变主干舍入；现已保持原分支 dtype，并增加 BF16 回归测试。旧训练和评估目录保留为 `training-before-dtype-fix`、`evaluation-8steps-before-dtype-fix`，旧失败报告保留为 `verification/actual-model-cache-before-fix.json`。本文表格只引用修正后从原权重重新训练的运行。检查点含结构配置、优化器、步数/轮次、恢复起点、随机策略，以及数据/模型/代码哈希。

运行最终数值检查：

```bash
docker exec fsd-miniworld-single-20261207 .venvs/depth/bin/python \
  tests/check_miniworld_pilot.py --sampling-steps 2
```

## 官方 40 步较长序列检查

使用种子 17、18 个 latent（69 张 RGB）、240×320、CFG=2，官方参数仍为 `num_sampling_steps=100`、8 个在途块、每次前移 5 步。实际日志确认每块 40 步，共 80 次窗口迭代。生成耗时 121.94 秒，首块可用延迟 56.37 秒；这说明官方异步日程的启动延迟与本实验顺序采样有明显区别。该序列只有一次 cache 提交，没有覆盖无限长序列的缓存淘汰稳态。

```bash
docker exec fsd-miniworld-single-20261207 .venvs/depth/bin/python \
  scripts/run_miniworld_official.py --total-latents 18 --steps 100 --seed 17
```

见 [完整配置和计时](../runs/miniworld-single-20261207/official-18latents-100steps/run.json)、[原始日志](../runs/miniworld-single-20261207/official-18latents-100steps/console.log)。这个包装器设置随机种子并记录出处，调用的是上游采样器；兼容改动只有裸权重读取与延后导入可选视频依赖。

## 感知指标依赖

LPIPS 0.1.4 仅安装到项目内 `.deps/miniworld`，没有替换现有 Torch。它使用官方 SqueezeNet1.1 权重，报告记录完整哈希。配置使用 SqueezeNet，数值不能当作 LPIPS-AlexNet 或 LPIPS-VGG 直接比较。

```bash
docker exec fsd-miniworld-single-20261207 .venvs/depth/bin/python -m pip \
  install --no-deps --target .deps/miniworld lpips==0.1.4
mkdir -p .deps/miniworld/torch-cache/checkpoints
curl -fL --output .deps/miniworld/torch-cache/checkpoints/squeezenet1_1-b8a52dc0.pth \
  https://download.pytorch.org/models/squeezenet1_1-b8a52dc0.pth
```

本次深度监督状态：冻结；轨迹训练状态：未开始；未来二维视频条件层：100 步试训。模型调用、输出形状、有限缓存、可重复比较和断点恢复已经验证；共享驾驶分支、虚拟视角重投影、连续新观测接入、少步蒸馏和实时部署仍属于后续工作。

# 在 DGX Spark 运行

2026-12-04 更新：原轨迹队列、三模型图像队列、1,000 步在线回放试跑及 8×8／14×14 网格对照均已完成。网格容器 `fsd-reality-grid-20261204` 于北京时间 19:53 正常退出。当前本任务没有训练进程。完整结果、命令和核验见 [最终报告](../runs/reality-grid-20261204/completion-review/index.html)。下文原队列启动说明保留供复查。

## TensorBoard 训练可视化

两组网格实验的已完成曲线已导入，任务名为 `images/grid8_full` 和 `images/grid14_full`。每组包含 1,205 个实际损失记录点；最后损失记录在 24,080 步，正式检查点为 24,092 步。完整验证每组只有最终一个点。最终权重分布已导入，未恢复已覆盖的旧权重。

2026-12-04 新增本地回放的在线训练模拟。实时任务名为 `navdp/online_replay_20261204`。它从第 4 轮最佳轨迹权重初始化，等待轨迹标签到达后做增量更新，混合历史样本，最多更新 1,000 次。曲线横轴是本次在线更新数。该实验使用已有训练记录和冻结的缓存特征，不是实时相机或新数据实验。具体范围、验证退化条件和恢复方式见 [在线回放状态](../runs/online-replay-20261204/STATUS.md)。

本机入口：[打开 TensorBoard](http://127.0.0.1:16006/)。服务容器为 `fsd-training-tensorboard-20261203`，只监听主机回环地址。它只读训练日志和检查点，使用 1 个 CPU、最多 3 GiB 内存，不使用 GPU。事件与服务记录位于 `runs/tensorboard-20261203/`。

- **SCALARS / TIME SERIES**：训练损失、裁剪前的整体梯度范数、检查点学习率、实际步数与验证指标。日志每 15 秒导入，服务每 15 秒重新扫描；页面可用右上角刷新按钮更新。
- **HISTOGRAMS / DISTRIBUTIONS**：各检查点张量的权重分布。每 5 分钟检查一次新检查点，每个张量最多均匀抽取 8,192 个元素。标签为 `weights_sampled/`，不是全部元素的精确分布。
- **HPARAMS**：初始学习率、批量大小、轮次预算、随机种子、参数量、编码器与样本范围。`sample_unit` 区分轨迹窗口和图像配对。
- **TEXT**：完整配置、运行命令、张量形状、数据范围与记录限制。

任务名为 `navdp/DepthPro2_full`、`navdp/reference_2000_steps` 和 `images/*_full`。单帧扩散、时序扩散产生真实日志后自动出现。`reference_2000_steps` 仅为 2,000 步对照，不能与更多步数的模型直接比较精度。不同任务的训练损失也不能直接比较。

`validation_selection/` 表示用于选择检查点的验证子集；`validation_full/` 表示训练器实际写入的完整验证；`diagnostic_oracle/` 单列按真值挑选候选的诊断结果。图像完整评估文件仍以 `eval-full-*/summary.json` 为准。权重历史从接入时可用的检查点开始，不能恢复已经覆盖的旧权重。当前没有逐层梯度或激活值记录。冻结的 UVE 不在这些训练检查点内。

独立导入程序为 `scripts/export_training_tensorboard.py`；启动脚本为 `scripts/serve_training_tensorboard.sh`。训练源码和既有快照未修改。查看导入状态可读取 `runs/tensorboard-20261203/export-state.json`。服务停止后可执行 `docker start fsd-training-tensorboard-20261203`；关闭面板服务可执行 `docker stop fsd-training-tensorboard-20261203`，这不会停止训练。

图像扩散和 Reality View 的当前实验入口见 [任务状态](../runs/reality-view-20261203/STATUS.md)。`fsd-reality-prep-20261203` 负责 CPU 图像解码；`fsd-reality-full-20261203` 在全部数据准备后顺序训练三个图像模型。两个容器都禁用 GPU，各限制为 4 个 CPU 和 12 GiB 内存。现有 `fsd-depthpro2-uve-20261203` GPU 队列保持原样。完整训练是后台长任务，是否开始梯度更新以 `runs/reality-view-20261203/pipeline-status.json` 和对应模型的 `progress.json` 为准。

在 Spark 主机的包根目录启动 Codex。主机负责编辑文件，容器负责运行 Python；挂载点 `/work` 对应同一份包。下列命令使用 Bash。建议先完成深度与轨迹检查，DINOv3 对照实验可单独安装。

## 启动容器

本包选用 `nvcr.io/nvidia/pytorch:25.11-py3`。NVIDIA 的 Spark 操作指南给出了这个镜像和 GPU 启动命令。该镜像内置 Python 3.12、CUDA 13.0.2 和 NVIDIA 构建的 PyTorch 2.10.0a0。这里给出固定标签，第一次运行请记录实际镜像摘要。 [Spark 官方步骤](https://build.nvidia.com/spark/unsloth/instructions) · [25.11 发行说明](https://docs.nvidia.com/deeplearning/frameworks/pytorch-release-notes/rel-25-11.html)

在主机上进入 `fsd-v15-dgx-spark` 目录。运行：

```bash
uname -m
nvidia-smi
docker pull nvcr.io/nvidia/pytorch:25.11-py3
docker image inspect nvcr.io/nvidia/pytorch:25.11-py3 --format '{{.Architecture}} {{index .RepoDigests 0}}'
docker run -d --rm --name fsd-v15-spark --gpus all --shm-size=8g \
  --user "$(id -u):$(id -g)" --env XDG_CACHE_HOME=/tmp/fsd-cache \
  --env PIP_CACHE_DIR=/tmp/fsd-pip --env MPLCONFIGDIR=/tmp/fsd-mpl \
  --mount "type=bind,src=$PWD,dst=/work" -w /work \
  nvcr.io/nvidia/pytorch:25.11-py3 sleep infinity
docker exec -it fsd-v15-spark bash
```

Spark 主机通常显示 `aarch64`，镜像架构应为 `arm64`。若真实图像存放在主机其他目录，在启动命令的镜像名前加 `--mount "type=bind,src=/实际数据位置,dst=/data/nuscenes,readonly"`。这个目录应含 `samples/CAM_FRONT` 等相机子目录。已有同名容器时，可用 `docker start fsd-v15-spark`（若已停止且保留）或 `docker exec` 进入运行中的容器。以下命令在容器的 `/work` 里执行。主机上的 Codex 也可用 `docker exec -w /work fsd-v15-spark 命令` 调用同一环境。

## 安装和自检

```bash
python3 scripts/check_environment.py --profile base --device cuda
bash scripts/setup_spark.sh depth
.venvs/depth/bin/python depth_bev_network.py --apple-encoder --full-size --device cuda
.venvs/depth/bin/python tests/check_geometry.py
```

自检输出记录 GPU 名称、计算能力、PyTorch 的 CUDA 版本，并在设备上完成矩阵乘法和反向传播，再与手算结果对照。最后一项几何检查使用 CPU 核查坐标方向。安装脚本继承镜像内的 PyTorch、torchvision 和 NumPy，并锁定它们的版本。依赖只装入 `.venvs/depth`。这套环境读取随包的苹果源码。脚本完成时将新增包版本写入 `.venvs/depth/installed-local.txt`。

DINOv3 对照实验使用另一套依赖。苹果源码声明 `huggingface-hub>=1`；本包选用的 Transformers 4.57.6 要求 `huggingface-hub<1`。两套环境各用自己的 Python 路径。

```bash
bash scripts/setup_spark.sh dino
mkdir -p runs
.venvs/dino/bin/python uve_dinov3_demo.py --weights weights/dinov3-vitl16 \
  --device cuda --preview runs/dino-six-views.png
```

模型权重和六张样图已在包内。首次拉取容器及安装 Python 依赖需要网络。离线站点可预先在联网的 ARM64 主机上保存同一镜像，用 `docker save`、`docker load` 搬运，并准备包含两套依赖及其传递依赖的 PyPI wheel 目录。wheel 应匹配镜像内的 Linux aarch64、Python 3.12 和系统库。把该目录挂到容器，例如 `/wheels`，再执行 `PIP_NO_INDEX=1 PIP_FIND_LINKS=/wheels bash scripts/setup_spark.sh depth`。DINO 环境用同一方式安装。包中没有容器层和 wheel 缓存。

## 核对单图深度训练

```bash
mkdir -p runs
front=(samples/surround/*__CAM_FRONT__*.jpg)
.venvs/depth/bin/python depthpro2_reference_depth.py "${front[0]}" runs/front-z.npy \
  --model S --fx 1266.417203046554 --width 640 --device cuda
.venvs/depth/bin/python depth_bev_network.py --depth-pair "${front[0]}" runs/front-z.npy \
  --apple-encoder --device cuda
```

这个检查完成一次深度监督更新。它能验证梯度经过特征转换层。轨迹训练需要同一场景的连续图像和未来位置。先用 `.venvs/depth/bin/python scripts/train_trajectory.py inventory --image-root /data/nuscenes` 统计真实图像齐全的窗口，再按总说明运行训练和验证。将训练输出和环境记录写入 `runs/`。

本机 25.11 容器默认启用 TF32。跨平台核对参考深度时，可给 `depthpro2_reference_depth.py` 加 `--disable-tf32`。2026-12-01 实测中，禁用后 2–66 米范围内与包内数组的最大绝对差从 0.2251 米降至 0.000683 米；接近无穷远的像素仍会放大逆深度的数值差，整图未通过 `rtol=atol=1e-4` 的一致性检查。详见 `runs/acceptance-20261201/depth-precision.json`。深度误差对照须固定精度设置，并将无穷远、训练范围外像素单独统计。

## 记录和排查

- `nvidia-smi` 在主机失败时，先检查 DGX OS 与 GPU 驱动。主机成功而容器自检报 CUDA 不可用时，核对 Docker 的 NVIDIA Container Toolkit 及容器启动参数。 [Spark 的 NGC 容器指南](https://docs.nvidia.com/dgx/dgx-spark/ngc.html)
- 如 `python3 -m venv` 报系统缺少 ensurepip，可在同版本镜像派生的容器里安装 Ubuntu 的 `python3.12-venv` 包，再进入该容器运行安装脚本。
- 如果 pip 报找不到依赖，记录失败包名、Python 版本与镜像架构。离线环境还应检查该 wheel 是否存在于挂载目录。
- Spark 共用 CPU 与 GPU 内存。训练可从批量 1、数据加载进程数 0 开始，在同一镜像中实测峰值内存与每步耗时。
- `/work` 下的结果会写回主机。完成后从主机执行 `docker stop fsd-v15-spark` 释放资源。再次启动容器应保留挂载路径、镜像及 Python 版本，使已建环境能继续使用。

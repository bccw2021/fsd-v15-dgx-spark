# 归档里有什么，如何复查或恢复

在同一台 Spark 上，已用归档的五个模型文件和白天原片重新生成一组预测。新的八张未来图逐像素等于原记录，三条轨迹、三个分数和首选编号也完全一致。测试在无网络、无服务端口的独立容器中完成，外部挂载原 Python 环境。原计划与恢复计划的评分规则逐项相同。两者的冻结时间与当时记录的文件指纹不同。比较双方使用同一白天行程的原始第 32 帧。此结果验证这个窗口在指定环境下可以恢复。[输出比对](../evaluation/archive-smoke/comparison.json) · [实际启动记录](../evaluation/archive-smoke/launch.json)

| 项目 | V1 中的状态 | 查找位置或取得方式 |
|---|---|---|
| 推理权重 | 已复制全部五个真实文件。Depth Pro 2-S、MiniWorld RE10K、Wan2.2 VAE、视频增量检查点和 RoadNavDP 末轮检查点 | [权重与文件指纹](../manifests/version.json) |
| 源码和配置 | 已复制本地模块、用到的上游源码、冻结推理配方、MiniWorld 提交的离线 Git 包及本地源码改动 | [映射清单](../manifests/copies.json) · [推理配方](../configs/sealed-final-recipe-deterministic.json) · [项目工作区状态](../manifests/git-status.txt) |
| 演示数据 | 已复制日间和夜间各一段完整 HEVC 原视频，以及配对需要的时间、位置、姿态、车速。每项有路径、大小和 SHA-256（文件的内容指纹） | [演示数据清单](../manifests/demo-files.json) |
| 训练和评分 | 已复制两个分支的日志、选模证据、视频直接父检查点、真实训练对、LPIPS 评分代码与权重。固定评估保存逐窗记录和抽查用的无损文件 | [视频训练](video.md) · [驾驶训练](driver.md) · [固定交付记录](../evaluation/delivery-summary.json) |
| 完整训练数据 | 全量原始 ZIP 和派生缓存按清单外部保存。10 个 ZIP 共 94,622,767,664 字节。清单提供固定下载地址、原路径和逐文件哈希。派生缓存可按原清单校验或从原片及冻结编码器重建 | [原始包](../manifests/data-archives.json) · [视频缓存](../manifests/data-external-caches.json) · [驾驶缓存](../training/driver/external-cache-index.json) |
| 运行环境 | 外部 NVIDIA GB10、驱动 580.126.09、原容器镜像和两个本地 Python 环境。原机挂载点分别是 /work/.venvs/depth 和 /work/.venvs/navdp。未打包容器和解释器 | [镜像标识、版本和挂载](../manifests/version.json) · [推理依赖记录](../configs/environment/installed-local.txt) · [评分依赖记录](../evaluation/scorer-launch.json) |
| 缺口 | 上游预训练全量记录、两个分支共同未曝光的测试行程、独立深度标签、量产 FSD 对标数据均缺失 | [数据交叉核查](../manifests/data-overlap.json) · [原始来源核查](../evaluation/evidence.json) |

工作区提交为 b7cd67088856a65f73dbfa912607b9da646d18d3。当前模型还使用未提交代码和被 Git 忽略的训练产物。恢复时要同时使用这份归档中的源码和权重。原始 JSON 中的路径保留当时的 /work 或 /cache 前缀，复制映射给出归档位置。许可证原件与模型卡随相关材料保存在 licenses 中。两个视频权重的模型卡标注 Apache-2.0。Depth Pro 2 的代码许可与权重许可分别保留。[复制映射](../manifests/copies.json) · [许可证索引](../licenses/README.md)

## 复查归档与指标

1. 进入 V1 文件夹。
2. 检查文件指纹。SHA256SUMS 覆盖归档中的普通文件，清单自身除外。
3. 比较两次推理，并对四个原审计窗口重新计算 PSNR 和首选轨迹误差。
4. 从失败案例原件独立重算位置和误差。两个复算脚本都只读文件。

```bash
cd /home/canpan_spark_1/fsd-v15-dgx-spark/V1
sha256sum -c SHA256SUMS --quiet
python3 evaluation/check_replay.py
python3 evaluation/examples/recheck.py
```

## 在原机另起一次离线推理

以下命令使用新建的空工作目录。归档本身保留原状。恢复工具会检查 MiniWorld 提交与冻结配方的源码指纹；目标目录已存在时会退出。此处只启动推理进程，执行一次后退出。首次编译和两次预热需要额外时间。

```bash
project=/home/canpan_spark_1/fsd-v15-dgx-spark
archive="$project/V1"
replay_dir="$(mktemp -d)/work"
python3 "$archive/configs/restore_layout.py" "$replay_dir"
docker run --rm --network none --gpus all --shm-size=4g \
  --user "$(id -u):$(id -g)" -w /work \
  --mount "type=bind,src=$replay_dir,dst=/work" \
  --mount "type=bind,src=$project/.venvs,dst=/work/.venvs,readonly" \
  --mount "type=bind,src=$archive/data/hub,dst=/cache,readonly" \
  -e PYTHONPATH=/work -e XDG_CACHE_HOME=/tmp/v1-cache \
  -e PYTHONHASHSEED=17 -e TORCHINDUCTOR_DETERMINISTIC=1 \
  -e TORCHINDUCTOR_CACHE_DIR=/tmp/v1-inductor -e TRITON_CACHE_DIR=/tmp/v1-triton \
  sha256:eea3fe49e8a583008e4ea66fbeb36b2a7a111db8e1e322d2f310fd697baad95b \
  .venvs/depth/bin/python scripts/run_miniworld_verified_online.py \
  --run runs/archive-smoke --clip day --max-outputs 1
```

容器运行时需要可写的临时缓存。换到另一台机器时，需要同架构的 GPU 软件环境，以及与原环境匹配的两个 Python 环境。本次在原 Spark 与原镜像上恢复过，其他硬件与新安装环境的等价性待核实。

## 能否续训

视频第 2304 步保存了适配器、优化器和随机状态。原末段训练器的预算是 2048→2304，重放这一段需要完整训练池和父检查点。驾驶第 5 轮保存了优化器、学习率计划和下一批位置，原五轮预算已用完。原入口会校验配置。两个分支若要增加新的训练步数，都需建立新的实验计划和选择对应的恢复入口。[视频恢复细节](video.md) · [驾驶恢复细节](driver.md)

## 8780 在归档时的状态

此前的交付记录验证过浏览器的四图对照、时间滑块和轨迹叠图。本次归档开始时，宿主机直连 8780 被拒绝。原容器于北京时间 2026-12-08 13:08:38 退出，退出码 137，容器记录的 OOMKilled 为 false。具体退出原因待核实。磁盘上的 running 字段来自最后一次心跳。本次只读查询原服务，离线恢复用独立容器和工作目录。离线图文报告可直接用浏览器打开。[历史浏览器核验](../evaluation/delivery-validation.json) · [归档时状态](../manifests/version.json)

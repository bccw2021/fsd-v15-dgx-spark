# V4 Stream　保持 Cruise 输出的离线加速

**47 个开发窗口均提速。当前重建和未来画面与 Cruise 逐像素相同。整段仍超过 0.8 秒。** 本目录提供只读推理和分批回调。没有改在线服务、训练或模型权重。

[同机实测与时限](../../runs/v4-stream-20261221/README.md) · [事先固定的口径](PLAN.md) · [原版 Cruise](../recover/README.md) · [训练和权重](../region/README.md)

## 数据如何流动

```mermaid
flowchart TD
  A["单前视历史 16 帧<br/>每 4 帧重置一次编码状态"] --> B["Depth Pro 2-S<br/>前三组取视觉特征，末组还取深度"]
  P["上一请求的完整分组<br/>核对片段、帧号、时间、内参与像素"] -.仅在缓存试验中复用.-> B
  B --> D["RoadNavDP<br/>冻结的驾驶分支"]
  B --> C["末组共享特征和深度"]
  W["同一相机最近 4 张宽图"] --> X["单独计算宽图特征和深度"]
  X --> G["历史检索、车辆跟踪和视频草稿"]
  D --> G
  C --> G
  C --> H["目标侧区域控制"]
  G --> E["Wan 编码，保留草稿外观"]
  E --> F["FlashRender 两步或四步"]
  D --> F
  H --> F
  F --> J["Wan 按 1、4、4 帧解码"]
  J --> K["当前重建单独保存"]
  J --> L["先交付未来 1～4 帧，再交付 5～8 帧"]
```

图 1　沿实线看主对照。虚线只用于另测的跨窗缓存。宽图来自同一镜头的不同裁剪，需要单独编码。来源为 [推理入口](engine.py)、[驾驶输入](../../V3/drive.py) 和 [生成路径](../region/predict.py)。

## 哪些计算变少了

1. [历史编码](history.py)固定输入网格和四个时间位置。CUDA 图让 GPU 重用已排好的计算指令。每次仍写入当次图像。只固定与画面无关的位置表。前三组共 12 帧保留视觉特征，跳过下游未使用的深度解码。末组及宽图仍计算深度。7 个大弯还使用原来的截止前约 50 毫秒观测做车辆关联。
2. [草稿](draft.py)在同一请求内复用投影网格。只在越出宽图的区域查找历史，保留邻域投票和插值需要的边缘格点。覆盖范围过大时退回原计算。没有更换相机、删除车框或裁掉边缘。
3. [Wan](wan.py)减少归一化、残差和两倍上采样中的拷贝。保留同一段内的时间状态，结束或异常时清理。第一张重建图不算未来帧。前四张未来图回到 CPU 后即可交付。更改卷积填充或内存布局的两条试验路径改变了数值，已排除。
4. [跨窗缓存](rolling.py)最多保留四组。只有录像、行程、片段、内参、时间、帧号和整组图像完全匹配，才复用视觉特征。换段、回放、间隔不符或异常时清空。缺帧或乱序会拒绝输入。原始视频按每秒 20 帧编号，帧组内部间隔两帧。相邻请求向前移动 10 个原帧时能共享三组。只缓存观察结果，不缓存生成画面、噪声或未来信息。

## 复查

在项目根目录执行。需要本机已有的 GPU 镜像、环境、输入和权重。镜像固定在 [infer.sh](infer.sh)。首次启动会装载模型。验证只在生成后读取封存输出。

```bash
bash V4/stream/infer.sh tr2 curve-07 --verify --compare
python3 -B -m unittest discover -s V4/stream -t .
python3 -B -m V4.stream.audit fast --check
python3 -B -m V4.stream.chart --check
python3 -B -m V4.stream.verify_cache --check
bash V4/stream/prefix_pair.sh
python3 -B -m V4.stream.previous --check
python3 -B scripts/check_versions.py
(cd V4/stream && sha256sum --quiet -c SHA256SUMS)
(cd runs/v4-stream-20261221 && sha256sum --quiet -c SHA256SUMS)
```

默认使用优化版。`--compare` 在同一进程依次运行优化版、原版、优化版。`--verify` 核对输入、中间结果、驾驶、当前画面与未来画面。单次推理可用 [Model.predict](replay.py) 的 `emit(start, batch)` 接收两批无损 RGB。起始序号为 1、5，各批形状为 4 × 256 × 448 × 3。回调同步执行，请勿在回调中再次发起预测。回放层只接受已登记的窗口。

`Bank(model).predict(key, emit=...)` 在串行工作进程内读取并核对同一份输入。每个模型只允许一条串行链。请求内有临时函数绑定。勿同时使用其他推理入口。更换权重后重建模型与缓存。缓存试验先调用 `encode_prior`，只运行上一组历史的视觉编码。当前 47 窗本身没有按半秒连续排列，连续服务吞吐量仍未测。

原始执行顺序由结果目录的 `wait-1` 至 `wait-9`、[工作日志](../../runs/v4-stream-20261221/gpu.log) 和 [第二轮缓存日志](../../runs/v4-stream-20261221/guarded.log) 保存。测量脚本只向空结果位置写入。再次生成正式记录需另建实验目录、调整实验路径并登记。上方只读命令不改封存结果。

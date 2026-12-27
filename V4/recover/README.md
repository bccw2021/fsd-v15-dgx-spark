# V4　转弯时的车辆恢复与 FlashRender 加速

**这是冻结模型的离线推理改动。** 车辆运动修正发生在 Wan 编码之前。背景修正发生在 Wan 解码之前。加速只替换 FlashRender 中一类矩阵运算。没有重训驾驶、生成器或适配器。演示服务仍使用原版本。

[47 窗结果](../../runs/v4-recover-20261214/README.md) · [逐帧对照](../../runs/v4-recover-20261214/viewer/index.html) · [预先固定的口径](PLAN.md) · [背景实验](second.md) · [速度复核](../../runs/v4-recover-20261214/speed.md)

## 数据流

```mermaid
flowchart TD
  A["单前视历史和截止帧"] --> B["Depth Pro 2 的深度和视觉特征"]
  B --> C["冻结驾驶分支给出位置与朝向"]
  B --> D["历史检索和几何、遮挡条件"]
  C --> D
  A --> E["历史车辆跟踪"]
  H["只在大转弯补查截止前一原帧"] --> E
  E --> F["横穿运动和刚入画车辆的位置"]
  D --> G["带运动的历史视频草稿"]
  F --> G
  G --> W["Wan 视频编码"]
  W --> P["FlashRender 读取原始编码"]
  D --> P
  P --> T["末步分开处理车辆和背景"]
  W --> T
  T --> J["Wan 解码后直接输出未来 8 帧"]
  J --> S["独立评分"]
  R["真实未来录像"] --> S
```

图 1　沿箭头看。补查的画面来自同一路相机。真实未来录像只进入评分。新增一帧不进入驾驶网络。

### 草稿中的车如何移动

- [横穿](motion.py)。先要求历史上三个时刻都有同一候选的检测。去掉转头带来的画面移动。用车框宽高变化和预测深度估计车辆靠近的速度，再沿驾驶分支请求的路径投影。车辆可以离开画面。通用近车放大方案叫 expand。它丢失了原有匹配，因此弃用。
- [刚进入宽图的车辆](half.py)。原有 10 Hz 匹配失败时，再检查截止前约 50 毫秒的原始帧。前后各找一次相同纹理。方向不符、亮度误差太大、匹配不唯一或有明显往返偏差时不用。短时观测只提供运动线索。它不能恢复相机一直没拍到的车。
- [位置与大小分开处理](radial.py)。用名义车高 1.55 米估计距离。沿用历史代码中 13 米/秒的接近速度假设。距离减少量不超过估计距离的 30%。[tangent](tangent.py)只据此修正方位变化，不按假定的距离额外放大车身。相机投影原有的缩放仍生效。两项假设都不是实测车速或精密测距。
- [背景](single.py)。沿用原版的车辆保护范围。中心画面以外只对有历史图像支持的部分加强草稿。旧控制器在出现入画车辆时已经加大了背景权重。此时降低中心背景中草稿所占的比重，避免重复加强。其余情况按相机主点的高度分开处理。主点是相机正前方落在图像上的位置。下方逐步增加路面纹理，上方多保留生成器的结果。主点高度只是近似分界。坡道上可能失准。
- [加速](linear.py)。在 30 个前馈模块的末层投影中，把同一份偏置按行共享，再执行矩阵乘加。只对单批次、指定形状、GPU 上的 BF16 推理启用。BF16 是一种 16 位浮点格式。形状不符或需要梯度时回到原实现。只验证了本机的完整对照和指定样本，换设备应重新核验。

### 复查

从仓库根目录执行。先检查文件，再检查输入和评分。原视频、[权重](../weights.json)、早期训练缓存与[原环境](run.sh)仍须可用。CPU 复核使用宿主机 Python。GPU 只读回放使用已有容器，加载模型需要时间。

```bash
(cd V4/recover && sha256sum --quiet -c SHA256SUMS)
(cd runs/v4-recover-20261214 && sha256sum --quiet -c SHA256SUMS)
python3 -B -m unittest V4.recover.test_recover
python3 -B -m V4.recover.half --check
python3 -B -m V4.recover.diagnose --check
python3 -B -m V4.recover.speed_review --check
python3 -B -m V4.recover.verify cruise --check
python3 -B -m V4.recover.robust --check
python3 -B -m V4.recover.view --check --browser
python3 -B -m V4.recover.score cruise --check --rescore
bash V4/recover/infer.sh curve-05 curve-07 --compare --verify
python3 -B scripts/check_versions.py
```

[推理接口](replay.py)返回当前重建帧、独立的未来八帧、驾驶输出和生成记录。只读命令会依次运行新版、旧自适应版、新版，再逐像素比对各自的封存结果。它只接受已有回放窗口。临时计算替换只适用于独立的串行工作进程。不同模型不要在同一进程并发使用。

在本轮实验目录为空的项目副本中，以下命令可从头生成正式候选。保留旧项目中的依赖和数据目录。请勿在已封存的目录里重复写入。

```bash
python3 -B -m V4.recover.half
bash V4/recover/run.sh 'predict cruise full'
python3 -B -m V4.recover.score cruise
python3 -B -m V4.recover.verify cruise
python3 -B -m V4.recover.stages cruise --draft
python3 -B -m V4.recover.stages cruise
python3 -B -m V4.recover.view cruise
```

本轮还对比了多个开发方案。[任务记录](../../runs/v4-recover-20261214/gpu-complete.log)和实验目录下的 wait 文件按序保留了参数。[评分筛查](screen.py)只用七窗。它沿用 24 弯道的行程权重，并假定其余窗口不变。正式报告从 47 个重新生成的窗口独立计算。

本轮完整对照页使用 `python3 -B -m V4.recover.view cruise tangent arrival crossing expand`。每个候选先分别运行 stages 的草稿和输出复核。只生成 cruise 时使用上面的单候选命令。

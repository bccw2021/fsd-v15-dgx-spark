# V4 自适应车辆保护

**把已跟踪的车辆与静态背景分开处理，能保住已经进入历史草稿的车辆。** 没进入草稿或位置偏差很大的车仍会丢失。本轮修改推理算法。全部权重冻结，未训练新模型。没有修改在线服务。

[看逐帧对照](../../runs/v4-trace-20261214/viewer/index.html) · [47 窗实测](../../runs/v4-trace-20261214/README.md) · [验收门槛](PLAN.md) · [第二轮诊断](plans2.md) · [正式候选规则](plans3.md)

## 连接方式

```mermaid
flowchart TD
 A["截止前单路录像和过去车速"] --> B["Depth Pro 2 视觉特征和深度"]
 B --> C["冻结驾驶分支"]
 B --> D["历史投影、检索和静态遮挡"]
 C --> D
 A --> E["历史检测和跟踪，外推车辆位置"]
 E --> G["历史视频草稿"]
 D --> G
 G --> W["Wan 原始视频编码"]
 W --> F["FlashRender 和分区域控制"]
 D --> F
 B --> P["目标位置的几何修正量"]
 E --> M["车辆在四帧内经过的范围"]
 M --> T["最后一步修正未来特征"]
 A --> S["截止帧可跟踪纹理数量"]
 S --> T
 P --> T
 W --> T
 F --> T
 T --> V["Wan 解码器"]
 V --> O["当前重建另存，评分只用未来八帧"]
```

图 1　看车辆经过的范围如何绕过静态遮挡判断。原始编码送给生成器，同时为目标侧修正提供外观依据。

1. [输入链](predict.py)使用冻结驾驶的 16 个历史时刻。保留已核实的 4 个编码端点。视觉特征形状为 1 × 384 × 16 × 28。单路宽图是同一传感器的 832 × 256 裁剪。预测输出为 448 × 256 像素。所有输入都来自截止时刻或之前。
2. [历史草稿](../draft.py)把车辆外观投到预测位置。旧分区域版只传静态遮挡和可见范围。新版同时记录 [车辆覆盖图](../../V3/occlusion/layers.py)。每个位置覆盖 8 × 8 像素，连续四帧取最大值。[前景保护](guidance.py)用邻域最大值和均值覆盖轮廓。它只描述当前跟踪假设，不能证明真实可见。
3. [原始视频编码](../../V3/codec.py)把草稿压成 1 × 16 × 3 × 32 × 56 的特征。第一个时间位置表示截止帧。后两个位置各表示四帧。FlashRender 始终读取未改写的编码。继续运行[上一版最后两步控制](../region/control.py)。
4. [目标侧先验](prior.py)用冻结的 417 到 16 通道投影估算修正量。它读取同一次编码的共享视觉特征、原始外观和几何信息。每个通道修正量限于正负 0.45。投影权重来自 [V3 原有训练](../../V3/train.py)，原训练使用固定朝向标签，迁移到转弯只经过本地开发回放。
5. [自适应规则](refine.py)只读当前图像上方 160 行。角点指便于跟踪的局部纹理交点。每个 32 × 32 像素区域平均不足一个角点时，用较弱的几何修正。否则用平衡修正。光轴在像面上横移不到 16 像素时，按位移比例降低新增修正。零旋转沿用分区域输出。这是经验规则，跨阈值切换有闪动风险。
6. [目标更新](target.py)发生在生成器完成最后一步后、Wan 解码前。它在压缩特征上做加权组合，等价于对末步积分结果作修正。未重新训练去噪网络。大转角沿用 4 步。局部权重由原细节网络给出。车辆经过的范围内，原始草稿的权重向 0.97 靠拢，静态几何修正衰减。背景修正乘以可见置信度及 0.85 或 0.60。小转角沿用 2 步。草稿权重分别从 0.65 或 0.50 起，另加 0.90 或 0.65 倍的几何修正。截止特征不改写。Wan 直接解码。未做成图覆盖、锐化或缩小转角。
7. [CPU 评分](score.py)在各窗口预测封存后读取未来实拍。保持原掩码和 2 步或 4 步规则。另对[草稿和编码往返](stages.py)逐框配对。[独立复核](verify.py)用 NumPy 重算覆盖图。使用同一个检测器，仍然无法替代人工身份标注。

## 如何复查

在已有本地权重、容器镜像和数据缓存的项目根目录执行。第一组命令只读已有实验。最后一个命令需要本机 GB10 和 Docker。

```bash
python3 -B -m unittest -v V4.trace.test_target
python3 -B -m V4.trace.motion_audit --check
python3 -B -m V4.trace.stages draft wan zero region anchor object guided preserve adaptive --check
python3 -B -m V4.trace.score adaptive --check
python3 -B -m V4.trace.verify --check
python3 -B -m V4.trace.view --check --browser
(cd V4/trace && sha256sum --quiet -c SHA256SUMS)
(cd runs/v4-trace-20261214 && sha256sum --quiet -c SHA256SUMS)
bash V4/trace/infer.sh curve-01 curve-03 --verify
```

加上 `python3 -B -m V4.trace.score adaptive --rescore --check` 可从无损原件再次运行整套评分。实际执行使用 [离线容器](run.sh) 和 [工作进程](worker.py)，命令文件依次记录在实验目录 wait-1 至 wait-6。在本轮目录为空的副本中可按下面顺序重建。阶段 train 仅整理既有特征缓存，未做梯度更新。正式预测命令不依赖前面缓存。

```bash
bash V4/trace/run.sh probe 'check large object guided preserve' train 'check dev-curves project balance detail' 'predict adaptive' 'check paired tr2 curve-01'
python3 -B -m V4.trace.motion_audit
python3 -B -m V4.trace.stages draft wan zero region anchor object guided preserve dev_project dev_balance dev_detail adaptive
python3 -B -m V4.trace.screen large wan object guided preserve dev_project dev_balance dev_detail
python3 -B -m V4.trace.screen curves dev_project dev_balance dev_detail
python3 -B -m V4.trace.score adaptive
python3 -B -m V4.trace.verify
python3 -B -m V4.trace.view adaptive object guided preserve --browser
```

依赖见[原清单](../weights.json)、[上次训练](../region/README.md)和本轮预测清单中的 code。另需 V3 的运动历史、检测器、细节网络和仓库内的 OpenCV。独立复制本目录无法运行。既有检查点、预测和正式报告均保留。

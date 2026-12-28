# V4.1-A　逐帧定位车辆、道路与运动误差

**最早的严重失配出现在历史投影。** 在 curve-15 的 +0.8 秒，原版把实拍左侧大车区域全部映到截止画面的车框外。Wan 往返无法从这份草稿找回车身。生成和最后融合还会改变车辆的可辨程度。请先打开[逐帧对照](../../runs/v41-diagnose-20261228/viewer/index.html)，再读[分组实测与失败案例](../../runs/v41-diagnose-20261228/README.md)。这两个入口需要本机实验包。

## 四幅图如何产生

```mermaid
flowchart LR
  X[截止前历史与截止帧] --> U[冻结视觉和驾驶分支]
  X --> A[历史投影草稿]
  U -->|预测位置、朝向、深度| A
  A --> W[Wan 视频编码]
  W -->|实际浮点编码另解码| R[Wan 往返对照]
  W --> F[FlashRender 与区域控制]
  U --> F
  F -->|单独重跑并校验张量| T[融合前解码对照]
  F --> C[目标融合和 Wan 解码]
  W --> C
  C --> P[成片]
  R --> S[同帧独立评分]
  T --> S
  P --> S
  A --> S
  Y[后续实拍] --> S
```

图 1　关注 Wan 往返和融合前解码的两条旁路。它们都不把诊断图送回模型。实拍只在评分时出现。

- [计划](PLAN.md)固定开发窗与门槛。单前视 comma2k19 的 23 个常规窗、24 个弯道窗，共 24 趟、19 个录制日。5 个大右转是弯道子集。未留出新的独立行程。原版为 V4 Stream fast，种子 17。40 窗两步、7 窗四步。第 0 帧只配准。每隔 2 个原始帧取一个目标，共 376 个未来时刻。
- [采集](capture.py)使用原 [Stream 推理](../stream/engine.py)。先跑 curve-15。校验驾驶候选、评分、首选、相机、特征、条件、噪声、实际草稿编码、成片和旧回放。用原生浮点编码再做一次 Wan 解码。无损 RGB 为 448 × 256 像素。
- [融合前对照](experiment.py)保留 FlashRender 内部区域控制。绕过最终目标融合与大转弯背景合并。每窗解码前的张量哈希必须等于原版记录的 base_latent。它不能隔离骨干网络和区域控制各自的影响。
- [逐帧评分](score.py)与[几何复核](geometry.py)在主机另跑。[跨组审计](audit.py)核对输入和控制量。每个窗口保留 draft.npy、wan.npy、rgb.npy、projection.npz、driver.json 与 result.json。图像按时间、高、宽、RGB 排列。projection.npz 保存最终先验调用的网格。flow 与 protect 只在草稿内改网格，后续先验仍使用原网格。折返率只在已验证两次调用共用网格的组间比较。
- [历史位移](history_flow.py)用同一相机最近 4 帧中的末帧与首帧求光流。光流表示同一区域在两张图之间移动了多少像素。[路面估计](road_fit.py)只读最近两帧与截止检测框。两者都核对原帧号、曝光时刻与历史宽图哈希。

## 改动边界

| 组名 | 输入和处理 | 适用范围 |
|---|---|---|
| baseline | 逐像素还原旧版 | 全 47 窗 |
| direct | 只在诊断时绕过两层最终融合 | 全 47 窗 |
| flow | 旋转位置和历史光流外推位置各占一半。超出宽图时回退 | 预测转角绝对值不超过 13.61° |
| protect | 沿用 flow。在未来压缩特征中给草稿编码再分配 75% 权重，保留 25% 原融合结果 | 同 flow，不改当前帧 |
| surface | 车辆框附近把光流权重增至 90%。有足够对应点时用历史路面投影。草稿和末端先验共用新网格。保留上述外观保护 | 预测转角绝对值不超过 5° 且向前超过 0.25 米 |
| soft | 在 surface 上限制车框边界的取样突变。两种运动估计的末帧分歧从 32 增至 68 像素时，额外车辆权重平滑降至零。顶部逐步转为纯旋转 | 同 surface |

表 1　所有条件按预测值选择。没有按窗口名称选择算法。超出条件的窗口回退原版。没有修改驾驶、机位、权重或成片像素。开发中看过这批实拍，不能据此估计泛化能力。

路面模型通过一个 3 × 3 矩阵描述近似平面的移动。它用双向特征跟踪排除不稳定点。至少 12 个点支持同一变换，且占比达到 60% 才启用。按目标时刻把矩阵连续应用到像素坐标上，最后只采样一次。第 4 帧开始减弱，到第 7 帧停止。车辆区避让。这个假设遇到坡度变化、突然转向或遮挡会失效。末帧的改进不能归给路面矩阵本身。分区组同时改变多项因素，尚未逐项消融。

## 复查

先在项目根目录执行以下命令。需要本机已有数据、历史结果、权重、主机评分依赖和固定的 GPU 镜像。完整目录约数 GB，未纳入 Git。仅复制源码无法离线恢复所有图片。

```bash
D=runs/v41-diagnose-20261228
sha256sum -c "$D/plan.sha256"
(cd "$D" && sha256sum --quiet -c SHA256SUMS)
python3 -B -m unittest -v V4.diagnose.test_score V4.diagnose.test_geometry
bash V4/diagnose/model_tests.sh
python3 -B -m V4.diagnose.history_flow
python3 -B -m V4.diagnose.road_fit --check
python3 -B -m V4.diagnose.score baseline --check --jobs 3
python3 -B -m V4.diagnose.geometry baseline --check
python3 -B scripts/check_versions.py
```

评分加上 `--check --rescore` 会重跑图像网络和检测器。只用 `--check` 会复用已存检测与图像分数，再核对无损文件、匹配、汇总和来源。geometry 的复核重新计算像素对应。两者都没有独立三维标注。

以下是从空结果目录重放的顺序。请在单独的完整实验副本运行，保留原有实验。run.sh 按指定次序执行单进程推理。主机使用 OpenCV 4.12.0、NumPy 2.3.5、PyTorch 2.10.0+cu130。推理使用 NVIDIA GB10、CUDA 13.0、PyTorch 2.10.0a0+b558c986e8.nv25.11。两侧 Python 均为 3.12.3。模型来源见 [V4 权重清单](../weights.json) 与本次 init 文件。

```bash
bash V4/diagnose/run.sh "capture baseline one" "capture baseline all"
python3 -B -m V4.diagnose.history_flow
python3 -B -m V4.diagnose.road_fit
bash V4/diagnose/run.sh "capture flow all" "experiment protect all" "experiment surface all" "experiment direct all"
bash V4/diagnose/soft.sh
for arm in baseline direct flow protect surface soft
do
  python3 -B -m V4.diagnose.score "$arm" --jobs 3
  python3 -B -m V4.diagnose.geometry "$arm"
done
python3 -B -m V4.diagnose.audit
```

原执行使用同一常驻进程和 wait 文件，soft 单独冷启动。历史中两次调度失败均未生成样本。旧的 unmixed 诊断漏掉大转弯背景合并，整组作废。已另存 direct 全量重跑并核对每个张量。保留旧日志与失败尝试。ablation/experiment.py 保留 protect 和早期诊断的原始实现。

全量生成后，用以下命令建立带切换的本地网页。脚本在已有 viewer 时拒绝覆盖。浏览器检查依赖本机已有的 Playwright 与 Chromium。

```bash
python3 -B -m V4.diagnose.view soft --also surface protect flow --unmixed
python3 -B -m V4.diagnose.browser_test
```

网页开关 `--unmixed` 只加载核对通过的 direct。浏览器测试生成 curve-15 的无框、有框截图和 curve-14 失败对照。输出目录内执行 `sha256sum -c SHA256SUMS`，项目根目录执行 `sha256sum -c runs/v41-diagnose-20261228/code.sha256`。

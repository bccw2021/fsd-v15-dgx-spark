# Depth Pro 2 + MiniWorld：扩大真实数据后的预先固定实验方案

制定日期：2026-12-07。实验目录：`runs/miniworld-expanded-20261207/`。本文规定训练、检查点选择和最终评价方法，不填入尚未产生的模型结果。实际完成状态、数量和测量值须由该目录中的清单、检查点和报告证明。

执行后记录（2026-12-07）：224 个窗口、1,000 次更新及 dev/test 全部 160 行五对照评价已完成。dev 选中第 1,000 步。独立 test 上正确特征相对 base 的 SSIM 从 0.7556 升至 0.7608，但 LPIPS-SqueezeNet 从 0.1304 变差至 0.1390；预定质量门槛未通过，因此未进入速度优化。生成 0.8 秒视频平均用时 2.520 秒，仅含采样和解码。完整数据、配对区间、固定样例视频及独立核验见 [本轮结果报告](../runs/miniworld-expanded-20261207/report.html)。下文保留原实验方案，不因测试结果改变选择规则。

本轮只回答：在冻结 MiniWorld、VAE 与 Depth Pro 2 的条件下，新增空间条件层是否利用了正确的历史视觉特征，并在独立道路行程上改善未来画面。先验证这一点，再决定是否做速度优化。这是单前视离线研究实验，没有特斯拉源码或权重，也不构成 FSD V15、六相机驾驶、动作控制或任意视角的复现。

## 数据范围与划分

使用 comma2k19 本地快照 `78813c0c78c52db1443a0a4e974b5d0fc5a7534d`，原始缓存只读。容器路径为 `/cache/datasets--commaai--comma2k19/snapshots/78813c0c78c52db1443a0a4e974b5d0fc5a7534d`。导出入口为 [prepare_miniworld_expanded.py](../scripts/prepare_miniworld_expanded.py)，继承既有单相机数据契约。

| 集合 | 有效窗口目标 | 完整行程目标 | 每行程窗口 | 用途 |
|---|---:|---:|---:|---|
| train | 192 | 24 | 8 | 条件层梯度更新 |
| dev | 16 | 4 | 4 | 在三个固定检查点之间选择 |
| test | 16 | 4 | 4 | 选定检查点后一次最终比较 |

三个集合按完整行程及录制日期隔离，每个选中日期使用一条行程。继承已有录制日期的训练/留出归属，再把留出日期分为 dev/test；先前小试跑使用过的验证日期不进入本轮 test。实际日期集合、行程、窗口原始索引和每个文件的 SHA-256 保留在最终清单中。

最初的 `data-pilot/` 导出有 212 个有效窗口，两个候选行程未通过时间间隔质量检查，未达到完整预算。该失败清单与日志保留。补选仅依据预先固定的行程排序、缺图/元数据和时间质量规则，在查看任何本轮模型结果之前完成；不得根据损失、画面观感或评价指标换样本。补齐数据写到独立的 `data-complete/`。模型缓存入口只接受 `status=complete`，并核对 192/16/16 个窗口和 24/4/4 条行程。

每窗包含 4 张截止时间之前的历史图，及 9 张连续目标图（第 0 张是当前观测，第 1–8 张是未来标签）。原始视频约 20 Hz，stride=2，导出约 10 Hz、448×256 RGB；预测跨度约 0.8 秒。窗口历史至末个监督时刻的支持区间不重叠，间隔检查使用真实时间戳。未来轨迹字段的监督跨度约 4 秒，故数据去重/间隔筛选同时考虑其支持区间，但本轮不训练轨迹模型。

## 观测、特征和几何条件

历史 RGB 的最后一帧必须逐像素等于 `rgb[0]`。每条历史时间戳不得晚于预测截止时间，时间必须严格递增。每个窗口重新初始化 [流式 Depth Pro 2](../scripts/depthpro2_streaming_uve.py) 的缓存，四张历史图依序编码，场景边界、大时间间隔、尺寸和焦距变化显式处理。只使用当前窗口自己的历史状态。

Depth Pro 2-S 使用 FP32、关闭 TF32；一次编码同时提供四个特征层和深度解码所需输入。缓存历史特征形状为 `[4,384,16,28]`。生成条件仅取最后一个、已融合历史的空间特征，并沿 3 个视频 latent 重复。特征网格插值只调整分辨率，不构成几何重投影；相同的 16×28 网格大小不能证明 Depth Pro 特征与 VAE latent 具有相同含义。

当前图像单独经冻结 VAE 编码，得到 `[1,48,1,16,28]` 初始 latent，作为唯一干净图像上下文。9 帧真值编码得到的 `[1,48,3,16,28]` 只作训练目标；缓存时另存整段首 latent 与独立首图 latent 的误差检查。未来 RGB、未来 latent 值、未来轨迹和优化位姿不得进入条件构造或生成输入。训练中的未来真值仅用于加噪和计算损失，最终生成从当前初始 latent 与随机噪声开始。

内参沿用 comma2k19 官方 [EON nominal 配置](https://github.com/commaai/comma2k19/blob/4c7f1a6e1957745beadc1def0e7225f559b09a2a/utils/camera.py)，经固定中心裁剪及等比例缩放同步更新，`fx=fy=350.84337349397595` 像素。它不是本行程逐帧独立标定；没有新增畸变标定或独立米制深度精度验证。具体裁剪和半像素中心换算见 [单相机接口记录](miniworld-single-camera.md#nominal-相机内参与预处理)。

所有预测时刻的查询位姿固定为 identity，产生相同世界坐标参考下的射线。**在 RE10K 位姿条件模型中，这意味着静止的世界相机，而道路目标画面来自移动中的相机，存在条件失配。** 不能将其称为“相机安装在车上，所以 identity 合理”。本轮保留此限制来检验视觉条件层，既不提供真实未来自车位姿，也不宣称解决了运动条件或新视角几何。缓存深度作为诊断保存，本轮不作为额外生成条件。

## 固定模型与训练预算

| 项目 | 本轮固定配置 |
|---|---|
| 基础生成模型 | MiniWorld RE10K 0.5B，全部原参数冻结 |
| 视觉模型 / VAE | Depth Pro 2-S / Wan2.2 VAE，均冻结 |
| 唯一可训练部分 | 新初始化空间条件层，474,752 参数，bottleneck=64，输出投影零初始化 |
| 初始化 | fresh adapter，不延续先前 100 步试跑权重 |
| 更新预算 | 1,000 次，batch=1，不按 test 结果延长或提前选择 |
| 优化器 | AdamW，学习率 `1e-4`，weight decay `0.01` |
| 随机种子 / 梯度裁剪 | seed=17，全局梯度范数上限 1.0 |
| 样本顺序 | 每个 epoch 对排序后的训练 sample ID 重新确定性打乱 |
| 检查点 | 累计第 250、500、1,000 步 |
| 数值精度 | MiniWorld/VAE 使用 BF16 autocast，UVE 使用 FP32 |
| 条件与上下文 | 一个干净观测 latent；最后历史 UVE 特征重复到三个 latent |

训练采用逐块独立的 logit-normal 噪声时间，shift=2.667；每块最多两个 latent，共享块内时间。首观测 latent 保持干净，只对未来 latent 的 `clean − noise` 流速度目标计算均方损失。没有 CFG 随机条件丢弃，评价固定 CFG=1。这是基于预训练模型的条件层适配，不是完整复现 MiniWorld 上游训练日程或重新训练视频基础模型。

训练只允许 train 样本进入条件与损失；dev/test 不参与梯度。正式检查点保存条件层参数、优化器、结构和数据配置、基础权重身份、累计步数、等效 epoch、RNG 状态及恢复起点。样本顺序由 `SeedSequence([17, epoch])` 决定，噪声由每步固定种子决定，恢复时延续累计步数对应的顺序。恢复前核对数据、配置、缓存与源码哈希；不将新的实验偷偷接到旧检查点上。

## 检查点选择与五个对照

三个检查点均只在 dev 的 16 个窗口上，以 `correct` 条件、固定 8 步采样计算未来帧 LPIPS-SqueezeNet。先在各行程内平均窗口，再等权平均四条 dev 行程，选择该值最小的检查点；精确并列时选步数更小者。保留三者分数和所选检查点 SHA-256。不得用 test 选检查点、选择步数、改变超参数或挑选展示窗口。

选定检查点后，dev/test 的全部窗口完成以下五个对照，test 仅进行这一次最终评估。所有生成对照使用同一接收窗口、当前初始 latent、射线、采样日程与逐样本配对随机种子。

| 报告 mode | 处理 | 要检验的问题 |
|---|---|---|
| `repeat_current` | 当前真实 RGB 直接复制到八个未来时刻 | 生成是否超过静态复制基线 |
| `base` | 冻结原 MiniWorld，无新增视觉条件 | 相对基础权重的变化 |
| `correct` | 所选条件层与该窗口自己的历史 UVE 特征 | 正确条件的结果 |
| `wrong` | 所选条件层，替换为同集合另一条行程的已观测 UVE 特征 | 改善是否依赖正确内容 |
| `zero` | 所选条件层仍存在，但特征及有效掩码关闭 | 条件关闭后的行为 |

错配使用 [条件构造器](../scripts/miniworld_experiment_condition.py) 的固定 donor 映射：仅按 sample ID、行程和集合元数据及 seed=17 选择，同集合、不同样本和行程，优先不同录制日；不看未来目标或评价结果。接收窗口的初始 latent 和射线不替换，donor 只提供其自身截止时间之前的特征。映射写入报告，不跨集合借用条件。

`zero` 从数学定义上应退化到 `base`；仍实际运行并核对这两个对照，防止缓存、精度或随机状态使预期等价失效。输出对未来特征敏感与输出质量改善分别检查，不能只因“画面发生变化”就声称模型利用条件改善了预测。

## 指标、统计单位与判定门槛

每窗输出 9 张 RGB，其中观测重建 `frame0` 单独保存，**全部未来质量指标排除 frame0，仅计算 frame1–8**。主要指标为 LPIPS-SqueezeNet（越低越好）与 SSIM（越高越好）；PSNR 和生成时间另列。使用无损 `uint8` RGB 计算，MP4/JPEG 仅用于观看。

LPIPS 固定 `lpips==0.1.4`、SqueezeNet 1.1 主干和 v0.1 校准权重，报告名称明确为 LPIPS-SqueezeNet。SSIM 固定 RGB 通道平均、11×11 Gaussian 窗口、sigma=1.5、population covariance、`data_range=1`、`K1=.01`、`K2=.03`，边界裁掉 5 像素。每窗先等权平均八张未来图，再在行程内等权平均窗口，最后等权平均行程。窗口等权结果仅为补充，不替代行程等权主结果。

[独立汇总器](../scripts/summarize_miniworld_expanded.py) 要求每窗五种模式完整配对，拒绝重复/缺失、集合或行程错配、非有限指标；提供最终 expected_samples 清单以检出整窗遗漏。置信区间以完整行程为重采样单位，保持同窗方法配对，bootstrap 10,000 次，seed=17，取 2.5%/97.5% 分位数。不能把八张帧或同一行程窗口当成独立样本放大样本量。

预先固定两道门槛，均只在最终 test 上判断：

1. **条件有效门槛 `gate`：** 至少四条完整 test 行程。`correct − base`、`correct − wrong`、`correct − zero` 三组比较的 LPIPS 95% 行程 bootstrap 区间上界均须严格小于 0，SSIM 区间下界均须严格大于 0，六项全部满足。还须有排除观测帧、配对生成种子、日期隔离及 test 未用于选检查点的来源记录。
2. **实用质量门槛 `practical_quality_gate`：** 上述条件有效门槛通过，并且 `correct − repeat_current` 的 LPIPS 区间上界严格小于 0、SSIM 区间下界严格大于 0。两道门槛都通过才令 `speed_optimization_eligible=true`。

均值有利但区间跨 0 不通过。速度、PSNR 或训练损失不能抵消 LPIPS/SSIM 门槛失败。若失败，报告具体失败项和所有行程结果，先分析条件、数据与运动失配；若后续另立训练方案，须明确这是新的实验，不能反复看同一 test 调参后仍称其独立测试。

四条 test 行程的 bootstrap 很不稳定；一次训练种子也没有覆盖训练随机性。六项条件区间及额外静态基线区间是预定的探索性诊断，没有多重比较校正；通过只支持本次样本上的暂定结论，不证明广泛道路泛化、真实感、安全性或可部署。指标表中的布尔声明不能独立证明没有泄漏，必须与数据、条件源码和运行记录相互核对。

## 执行顺序与证据保存

以下为固定入口，使用已有 `fsd-miniworld-single-20261207` 容器、工作目录 `/work`、`.venvs/depth`。`prepare` 在 `data-complete/manifest.json` 验收完成后执行，生成真实 UVE/VAE 缓存；该命令不代替原始数据导出。命令是执行方案，列出它们不表示阶段已经完成。

```bash
docker exec -w /work fsd-miniworld-single-20261207 \
  .venvs/depth/bin/python scripts/run_miniworld_expanded.py prepare \
  --run /work/runs/miniworld-expanded-20261207

docker exec -w /work fsd-miniworld-single-20261207 \
  .venvs/depth/bin/python scripts/run_miniworld_expanded.py train \
  --run /work/runs/miniworld-expanded-20261207

docker exec -w /work fsd-miniworld-single-20261207 \
  .venvs/depth/bin/python scripts/evaluate_miniworld_expanded.py --stage select \
  --run /work/runs/miniworld-expanded-20261207

docker exec -w /work fsd-miniworld-single-20261207 \
  .venvs/depth/bin/python scripts/evaluate_miniworld_expanded.py --stage evaluate \
  --run /work/runs/miniworld-expanded-20261207
```

只有中断恢复时才使用已有检查点。例如从第 500 步继续到固定预算 1,000 步：

```bash
docker exec -w /work fsd-miniworld-single-20261207 \
  .venvs/depth/bin/python scripts/run_miniworld_expanded.py train \
  --run /work/runs/miniworld-expanded-20261207 \
  --resume /work/runs/miniworld-expanded-20261207/training/checkpoint-500.pt
```

最终报告必须保存：原数据快照与原始成员哈希；最终窗口、行程和日期清单；补选/拒绝原因；预定方案；UVE 配置/权重/源码签名；VAE、MiniWorld、缓存、检查点和评价源码哈希；实际命令、设备、依赖版本；训练逐步样本和损失日志；dev 三个检查点分数与选择记录；五对照 donor/seed；未来逐帧与逐窗指标、无损 RGB、行程配对差值及 bootstrap 区间。报告实际有图窗口数，不用预算数代替完成数。

耗时须说明是否包含 UVE、首图 VAE 编码、条件构造、去噪、流式解码、模型加载及文件写入，分别记录采样步数与峰值 CUDA 分配。0.8 秒视频跨度不代表 0.8 秒端到端延迟；本轮质量门槛前的计时只作观测，不构成实时性结论。

## 固定来源与结果边界

基础版本与前次流程验收来源见 [单相机实验记录](miniworld-single-camera.md)。本轮必须重新记录自己的样本范围和测量，不能把此前小样本数值写成扩大数据后的结果。

| 组件 | 固定来源 / SHA-256 |
|---|---|
| MiniWorld 源码 | [e484206bbd4360ae56ed8abad51c83f2457ac092](https://github.com/zhao-yian/MiniWorld/tree/e484206bbd4360ae56ed8abad51c83f2457ac092)，本地兼容/数值修复另由源码哈希记录 |
| MiniWorld 权重 | `zhaoyian01/MiniWorld`，revision `bab41c6db7375ac97bee74b5db5b04debeb8fda9`，`MiniWorld_0_5b_re10k.pt`；SHA-256 `184c135964a212907de77a4a00e6a9e7ca6bae0eb74377ee8cd68dfca0e3fc9d` |
| Wan2.2 VAE | `Wan-AI/Wan2.2-TI2V-5B`，revision `921dbaf3f1674a56f47e83fb80a34bac8a8f203e`，`Wan2.2_VAE.pth`；SHA-256 `20eb789667fa5e60e7516bf509512f6cb61f01b0aa0695eadaea930c13892b36` |
| Depth Pro 2-S | 本地 `Depth Pro 2/models/DepthPro2-S/model.safetensors`；SHA-256 `583c4d630779fd231f969c738733624963ad34bd3c29f9c64088257e3436f97c` |

生成条件层、深度分支和驾驶分支分开报告状态：本轮只训练新增生成条件层；深度继续使用原始冻结权重，未新增监督；轨迹头没有在本轮更新或评价。本方案无论是否通过质量门槛，都不自动支持六相机、规划闭环、车辆上方视角、条件均值流蒸馏或 AI4 性能结论。

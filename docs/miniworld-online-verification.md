# 单相机在线回放与延后核验

当前是 **原始道路视频回放 → 新鲜编码 → 视频预测及轨迹预测 → 真实后续帧到达后评分** 的研究演示。它不是实车控制，也不是 Tesla 量产系统复制。两个分支共用 Depth Pro 2 权重对象，但按各自训练规格分别重编码，不是同一次编码结果。

每次预测都重置视频 UVE，再编码当前窗口的四帧，KV 仅在这四帧内使用；不是跨整个视频连续保留的共享特征流。视频以**当前观测帧的静态先验＋确定性残差**预测未来，没有实现官方跨段滚动生成 KV 或条件均值流。驾驶头选出的规划轨迹**没有进入视频条件**；视频的运动条件仍是过去 CAN 速度下的直行假设。

本次运行目录为 [`runs/miniworld-verified-online-20261208`](../runs/miniworld-verified-online-20261208/)。[原资料清单](../runs/miniworld-verified-online-20261208/evidence.json)保持不变；[运行证据](../runs/miniworld-verified-online-20261208/runtime-evidence.json)另行绑定真实记录。动态分数以 [evaluation-summary.json](../runs/miniworld-verified-online-20261208/evaluation-summary.json) 为准，本文不固化尚在更新的均值或样本数。

| 对照项 | 原始披露或来源 | 本地实现与运行证据 | 当前状态与限制 |
|---|---|---|---|
| 共享视觉编码 | 图解引用的 [Tesla 原帖](https://x.com/elonmusk/status/2124458557525397780)本次无法读取，细节**待核实** | 实际 hook 每次预测记录 8 次 encode：视频 4 次 `256×448 → 16×28`，驾驶 4 次 `192×256 → 12×16`；编码器 object ID 相同，调用 ID 不同；视频每预测重置后使用局部四帧 KV | `same_encode=false`、`shared_features=false`。驾驶入口另有 `RoadNavDP.sample batch.rgb` hook，实际形状 `[1,4,8,384]`；不能写成同一特征同时送两分支 |
| 视频生成 | [MiniWorld 作者仓库](https://github.com/zhao-yian/MiniWorld)公开块因果 DiT 与 Rectified Flow | 本地从 RE10K 权重适配，最终使用已冻结的 UVE/LoRA 确定性残差候选，预测原相机未来 8 帧 | 不是 Tesla 原始权重，也不是原论文采样器或已实现的条件均值流；未实现任意虚拟视角 |
| 驾驶预测 | [comma2k19 官方说明](https://github.com/commaai/comma2k19)提供道路视频、CAN 与融合定位 | 已训练 RoadNavDP 给出 3 条候选、每条 8 点；按模型分数选首选。待同 epoch 的未来 4 秒到达，独立 CPU 进程读融合位姿评分 | 报告首选 ADE/FDE及同窗过去 CAN 恒速基线。坐标为相机/设备原点，x 向前、y 向左；融合定位不是独立物理真值，无闭环车辆控制 |
| 画质 | [SSIM 作者页面](https://ece.uwaterloo.ca/~z70wang/research/ssim/)与 [LPIPS 作者仓库](https://github.com/richzhang/PerceptualSimilarity) | 已保存无损 RGB；仅未来第 1–8 帧与按原帧号到达的真值比较，基线重复当前帧 | 只是已曝光片段的配对诊断。图像相似或帧间 RGB 变化不能证明运动、物体行为或安全正确 |
| 时延 | 本地实测，不能从 Tesla 数字外推 | 分别记录输入时钟、模型各阶段、原子发布后时间、独立评分耗时及浏览器回执估计 | 输入 1× 回放不等于模型实时。逐目标时刻判迟到；0.8 秒片段长度不是第 1 帧的 0.1 秒截止时间。浏览器回执不是屏幕实际扫描时刻 |
| 泛化范围 | [数据曝光清单](../runs/miniworld-verified-online-20261208/data-independence.json) | 原 ZIP 目录 2035 段、178 路线、89 天；驾驶训练与验证并集覆盖全部路线 | 两段演示是视频开发集、驾驶训练集。共同未曝光路线/日期均为 **0**，不能报告整体独立测试成功 |

## 时钟、配对与统计

原视频约 20 Hz，每隔一帧输出一次约 10 Hz 观察；CAN 只取该帧之前的最新记录。视频使用最近四个 0.1 秒间隔观察，驾驶使用四个 0.5 秒间隔观察，首次需约 1.5 秒历史。推理忙时选最新完整窗口，跳过的输入帧单独计数，不堆积预测队列。

`predictions/` 保存不可变预测，`arrivals/` 保存同一回放 epoch 的到达证据；视频目标为原始帧号 `anchor+2…16`，轨迹为 `anchor+10…80`，允许时间偏差固定 25 ms。不用最近邻替代缺帧。未到达为 `waiting`；原帧已越过或片段关闭仍缺失则为 `missing`。暂停改变目标时钟的样本不进入及时率。CPU 评分独立运行，固定 **2 线程**，不把未来标签送入推理。

画质使用 RGB `[0,1]`、LPIPS-SqueezeNet v0.1、Gaussian11/σ1.5 的 SSIM，以及浮点64误差累积的 PSNR；帧0排除。每个4秒源时间槽取首个发布预测，最多256个不同路线/锚点窗口；重播同窗去重，窗口先在路线内平均，再对路线等权平均。仅两条已曝光路线，不据此给总体泛化置信区间。

本次固定计划 SHA-256：`8824f94ac0cd58912c0e042e2b1a0eb6c90ee20e5ab4414404c7ab203b383336`。推理 `launch.json`、评分 `scorer-launch.json` 和预测都绑定它。预热单列 `warmups.jsonl`；评分耗时不混进模型耗时，JSON发布与浏览器显示分别记录。图像与轨迹是否更好、是否赶得上各个截止时刻，均读取当前配对结果，不由“程序已运行”推导。

视频候选仍是原正式 `checkpoint-2304.pt`（SHA `799123ff…f9c657`），驾驶仍是原 `road-navdp/last.pt`（SHA `e4283a60…1d22b`）；本回放不训练、不覆盖正式检查点。完整路径与哈希见运行证据。

## 在新目录重新运行

**不要在现有目录重启 GPU worker，也不要删除 launch、epochs、预测或评分证据。** UI 中“重播”只在同一进程内创建新 epoch；进程重启必须用新的运行目录。先让原 worker 正常退出，并确认 GPU 没有另一训练或推理任务。以下是复现步骤，不会由本文自动执行。

在仓库根目录设置一个此前不存在的目录名，例如 `runs/miniworld-verified-online-retry01`。主机 `/home/canpan_spark_1/fsd-v15-dgx-spark` 对应容器 `/work`。三个终端使用同一个新目录；新进程会冻结自己的计划并写新 launch，旧输出不复制为新证据。

```bash
docker exec -w /work \
  -e PYTHONHASHSEED=17 -e TORCHINDUCTOR_DETERMINISTIC=1 \
  -e TORCHINDUCTOR_CACHE_DIR=/work/runs/miniworld-optimize-20261207/deterministic-compiler-cache/inductor \
  -e TRITON_CACHE_DIR=/work/runs/miniworld-optimize-20261207/deterministic-compiler-cache/triton \
  fsd-miniworld-single-20261207 .venvs/depth/bin/python \
  scripts/run_miniworld_verified_online.py \
  --run runs/miniworld-verified-online-retry01 --clip day
```

看到新目录已生成 `evaluation-plan.json` 后，在第二终端启动独立评分：

```bash
docker exec -e CUDA_VISIBLE_DEVICES= -w /work fsd-miniworld-single-20261207 \
  .venvs/depth/bin/python scripts/score_miniworld_verified_online.py \
  --run runs/miniworld-verified-online-retry01
```

第三终端启动回环地址服务。当前服务固定使用 8780 端口；先正常关闭此前的页面服务，勿同时启动第二个同端口服务：

```bash
python3 scripts/serve_miniworld_verified.py \
  --run runs/miniworld-verified-online-retry01
```

浏览器打开 `http://127.0.0.1:8780`。首次编译和预热可能较久；等待运行状态与预测记录确认，不能把服务能打开视作模型已就绪。新目录未生成文献/数据清单时，这些面板可能为空；不得把旧运行证据冒充新会话。需要停止时在各自前台终端正常中断，保留所有文件。

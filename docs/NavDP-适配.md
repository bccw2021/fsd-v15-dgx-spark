# NavDP 参考与驾驶接口适配

**2026-12-02 更新：** 已实现独立的 InternData-N1 VLN-CE/R2R 离线 NavDP 适配分支，并启动全量缓存任务，见 [完整范围、方法差异与任务状态](../runs/navdp-intern-full-20261202/STATUS.md)。下文“尚未完成”等状态是 12 月 1 日核查时的历史记录；六相机驾驶迁移和原版 ESDF 安全 critic 仍未完成。

新增代码为 `scripts/navdp_intern_data.py`、`scripts/navdp_intern_model.py`、`scripts/prepare_navdp_intern.py`、`scripts/train_navdp_intern.py` 和 `scripts/run_navdp_intern.py`。完整八层模型已通过实际训练/验证和恢复检查。全量正式结果须等待流水线完成，不能引用短程检查指标作为模型能力。

配套官方 InternNav 源码现在保存于 `source/InternNav`，固定提交 `7a5c62400ac45b313d9b709c740b64191556a242`。其 `internvla_n1_lerobot_dataset.py` 明确给出了本机这类 VLN-CE parquet 的相机俯仰转换与 `/1000` 深度读取，填补了此前单位/坐标的未核实项。记录步长不作为真实秒数控制频率；没有把未来目标字段输入无目标策略。

本次保留 NavDP 的冻结预训练 RGB、可训练深度 ViT、查询融合、Transformer 去噪与候选评分方法，并明确调整：RGB patch 从 16×16 池化到 8×8；只训练无目标分支；评分标签用示范匹配替代不可获得的 ESDF 障碍监督；原生输出为三条 24 步轨迹。对应的原版训练方法与标签需求见 [官方训练器](https://github.com/InternRobotics/InternNav/blob/7a5c62400ac45b313d9b709c740b64191556a242/internnav/trainer/navdp_trainer.py) 和 [官方 NavDP 数据读取器](https://github.com/InternRobotics/InternNav/blob/7a5c62400ac45b313d9b709c740b64191556a242/internnav/dataset/navdp_lerobot_dataset.py)。

本记录基于本地 `source/NavDP` 的 `bff5eb8857f50e082243fb455d312409daabc3aa`，核查日期为 2026-12-01。该目录作为算法参考；本次没有修改上游源码，没有加载 NavDP 检查点或启动其训练。它不提供特斯拉 FSD 的实现证据。[上游仓库](https://github.com/Sage-PhysicalAI/NavDP) · [NavDP 论文](https://arxiv.org/abs/2505.08712)

## 可借鉴的三个部分

|部分|本地源码证据|在当前驾驶原型中的对应位置|
|---|---|---|
|视觉和深度的时序融合|`baselines/navdp/policy_backbone.py:33` 的 RGB-D backbone 使用视觉 token、深度 token 和学习查询压缩历史特征；agent 传入历史 RGB 和当前深度|保留现有多相机标定、空间投影和车身位姿配准，在配准后的时序特征上比较查询式融合与现有 ConvGRU|
|条件扩散轨迹生成|`policy_network.py:63` 预测噪声；`:93` 的推理默认采样 16 条、去噪 10 步|将扩散头做成独立对照项，共享已有视觉特征。正式接口仍输出 3 条 × 8 个未来 xy 位置|
|候选轨迹评分|`policy_network.py:83` 的 critic 接收候选动作和视觉特征；`:117` 按模型评分排序|保持模型自行选出的首选轨迹为主指标；真值选出的最优候选仅作覆盖诊断|

这三点是可实现的研究方案，不表示接入已完成或精度已有提升。NavDP 论文中的仿真监督、训练数据和指标也不能当作本项目实测结果。

## 不能直接复制的约定

当前接口是四个历史时刻、每时刻六台相机，车身坐标 x 向前、y 向左、距离为米，预测三条候选、每条八个未来位置。NavDP agent 默认为八帧记忆和二十四个预测点。其代码对三通道输出执行 `cumsum(naction / 4.0)`；该缩放不是本项目的车辆时间步定义，第三通道的语义也不能仅凭维数推断为航向角。

`policy_agent.py:76` 把小于 0.1 和大于 5 的深度设为零。驾驶实验应继续使用自己的深度单位、有效范围和无效值掩码，并同步更新缩放后的相机内参。当前项目的 2–66 米深度分桶不能换成这个室内预处理。

`policy_backbone.py:59` 的整个 RGB-D forward 位于 `torch.no_grad()` 内，包括融合层和投影层。若参考其结构训练新的融合模块，需明确区分冻结的基础编码器和应参与反向传播的新增层；仅调用 `.train()` 不会解除 `no_grad`。

`NavDP_Policy` 自身默认八层解码器，而 `NavDP_Agent` 默认十六层。agent 的位置参数调用还将 `device` 传到了 policy 的 `channels` 参数位置。接入时应采用显式关键字参数，并验证架构与检查点一致，不能依靠 `strict=False` 掩盖未加载的参数。本次未发现本地 NavDP 权重文件。

`baselines/x-navdp/config/x-navdp_config.yaml` 的控制速度上限为 0.5 m/s、角速度上限为 0.5 rad/s，对应机器人导航实验。它的训练入口是依赖仿真、奖励和预训练检查点的在线后训练流程，不是现成的 InternData parquet 离线训练器；这些机器人控制约束不用于车辆。

## 与本地数据配合

缓存核查见 [2026-12-01 数据记录](../runs/data-audit-20261201/REPORT.md)。本机 InternData-N1 的 R2R 场景适合研究室内视觉、深度与导航策略；comma2k19 提供道路前视视频。两者都不能直接填入现有 nuScenes 六相机索引。

InternData 样例包含五种相机高度/俯仰设置，不是六台环视相机。样例 parquet 的步间时间为 1/30 秒、平移步长中位数约 0.25 米；目前没有核实生成器对时间的定义，不能据此宣称观测到 7.5 m/s 的运动。深度 PNG 到米的比例、pose 的参考系也需从生成源码确认。`goal.*` 与 `relative_goal_frame_id.*` 指向未来目标的字段必须单独核对来源；未来标签不作为预测时已知的导航输入。

comma2k19 可以支撑独立的单前视轨迹实验。其 ECEF 位姿与四元数约定需按官方说明转换到相机的前/右/下坐标，再处理左正方向；相机原点与车身原点的差异仍需标定。回顾式优化得到的位姿适合作为标签，不能未经核查就用其未来信息构造在线输入。CAN 速度须按最新过去时间匹配，不能选择预测时刻之后的记录。[comma2k19 官方格式](https://github.com/commaai/comma2k19)

## 实施顺序与验收

1. 先确认数据和任务：继续六相机驾驶时补齐 nuScenes 图像；使用 comma2k19 时建立单前视实验配置；使用 InternData 时建立独立的室内任务配置。缺失相机不能用复制前视图片冒充。
2. 冻结一份可审计的数据清单。按完整场景或完整行程划分；检查视频解码、曝光/采样时刻、标定、实际有图窗口和时间间隔。导航未知时明确填未知。
3. 先建立当前回归轨迹头和速度外推对照，再单独增加扩散生成与评分。固定窗口、图像尺寸、坐标、随机种子、训练步数和三条候选的评估口径；若额外采样更多候选，另列该设置及耗时。
4. 去噪目标可使用轨迹监督；评分头可学习候选与示范轨迹的匹配程度。没有碰撞、可行驶区域或闭环奖励标签时，该分数不称为安全概率。
5. 报告 top1 ADE/FDE、oracle 覆盖诊断及同窗口恒速基线。检查点保留结构、归一化、扩散配置、优化器、轮次、恢复起点、数据划分和分支训练状态。合成前向/反向只验证程序，不作为驾驶能力证据。

当前状态：数据与源码核查已完成上述范围；NavDP 迁移、扩散轨迹训练、道路评估和二维场景显示训练尚未完成。此前 CUDA 验收与深度单步监督的状态见 [Spark 验收记录](../runs/acceptance-20261201/REPORT.md)。

2026-12-02 补充：现已完成独立的 comma2k19 单前视回归轨迹头训练和离线验证，作为扩散头之前的对照，见 [真实训练记录](../runs/comma-pilot-20261202/REPORT.md)。这次使用冻结的 Depth Pro 2-S、GRU 时序融合和三候选回归/评分；未接入 NavDP 扩散头。坐标转换已查到 comma2k19 上游 `utils/camera.py`：对标准 Hamilton 四元数矩阵取转置，再左乘 ECEF 位移，才能得到设备前/右/下方向；转换到本实验前/左方向时再翻转 y。该具体公式补充并限定了前文对官方格式的概述。

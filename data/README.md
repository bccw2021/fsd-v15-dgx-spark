# 在 Spark 上使用真实行程数据

本机其他缓存的适用范围、场景数量和已完成检查见 [InternData-N1 / comma2k19 核查](../runs/data-audit-20261201/REPORT.md)。当前训练入口仍使用下述 nuScenes 六相机契约；其他数据尚未转换为该索引。

另有独立的单前视入口 `scripts/prepare_comma_pilot.py` 与 `scripts/train_comma_pilot.py`，已经在 comma2k19 子集完成训练，见 [运行记录](../runs/comma-pilot-20261202/REPORT.md)。该入口以相机原点为坐标基准，按录制日期/完整行程隔离划分，输入过去 RGB 与 CAN 速度；没有将它伪装成 nuScenes 六相机数据。

2026-12-02 新增 InternData-N1 室内 RGB-D 分支：`scripts/prepare_navdp_intern.py`、`scripts/train_navdp_intern.py` 和后台入口 `scripts/run_navdp_intern.py`。五种相机设置独立处理，八帧历史、24 个未来动作步；按官方 VLN-CE 读取器将深度毫米转米，位姿转换后使用相机原点。全部 49 个缓存场景参与准备，39/10 场景划分及缺失/异常窗口计数见 [NavDP 任务记录](../runs/navdp-intern-full-20261202/STATUS.md)。

本包带有 nuScenes v1.0-trainval 全部 850 个场景的帧索引、相机标定、车身位姿和轨迹标签。六张原图放在包根目录的 `samples/surround/`。其余图像可从已有 nuScenes v1.0-trainval 的 `samples/CAM_*/` 目录读取。索引使用这一版本的样本编号。[nuScenes 下载入口](https://www.nuscenes.org/nuscenes) · [数据条款](https://www.nuscenes.org/terms-of-use) · [表结构说明](https://github.com/nutonomy/nuscenes-devkit/blob/master/docs/schema_nuscenes.md)

2026-12-03 新增 Depth Pro 2 UVE 适配。道路分支复用已逐文件校验并从真实 RGB 重算核对的 Depth Pro 2 特征。室内分支使用 `scripts/prepare_depthpro2_intern.py` 从全部 49 个原始场景归档重新编码；完成后逐窗口核对原划分、位姿和深度标签。新特征目录是 `runs/depthpro2-uve-20261203/data`。完整场景标记 `all_cached_scenes=true` 前只用于明确标注的流程检查。旧深度图采用硬链接复用，内容在准备时核对，后续必须保持只读；RGB 特征不复用旧 Depth Anything 缓存。实时状态见该运行目录的 `pipeline-status.json`。

2026-12-03 新增 `scripts/prepare_reality_data.py`。它读取全部 49 个 R2R 归档，保存同一 parquet 记录步的五相机 RGB-D 与位姿。按固定的五组源→目标映射建立图像训练对；全部源相机和目标相机都被覆盖。RGB 缩为 64×48，深度用最近邻缩放。配对依据是同一记录行、时间字段和恒定相对位姿，不声称具有实测曝光时间。79° 水平视场角来自上游配置，并通过训练场景选择、留出场景复核。目标是真实记录的模拟画面；几何投影是单独的派生基线。相同五相机 RGB 序列按内容哈希去重，原始记录不删除。`full-data/manifest.json` 记录有效数量、重复排除、原始归档哈希和 UVE 版本。全量清单生成前禁止正式训练。comma2k19 缺少本任务的同步目标相机画面，未加入跨视角生成训练。详见 [图像任务状态](../runs/reality-view-20261203/STATUS.md)。

2026-12-04：上述 49 场景准备已完成。图像去重后有效训练配对 770,915 个，验证配对 129,905 个。网格对照已从同一批 900,820 张源图像完成同次双网格特征提取；两组均完成一轮全量训练及完整验证，原缓存只读保留。新缓存目录为 `runs/reality-grid-20261204/full-cache`，实际阶段见 [对照状态](../runs/reality-grid-20261204/STATUS.md)。

## 先跑通一个训练窗口和一个验证窗口

从包根执行。先将清单中的原始 JPEG 从自己的数据集复制到数据盘。保留 `samples/CAM_*/文件名.jpg` 的相对目录。以下命令适用于 Linux，`/mnt/nuscenes` 是已取得的数据源，`/data/nuscenes` 是本例选用的目标目录。

```bash
mkdir -p /data/nuscenes
rsync -a --files-from=data/first_causal_train_missing_images.txt /mnt/nuscenes/ /data/nuscenes/
rsync -a --files-from=data/first_causal_val_missing_images.txt   /mnt/nuscenes/ /data/nuscenes/
python scripts/train_trajectory.py inventory --image-root /data/nuscenes
```

两份清单各列出 24 张照片。训练清单使用一个场景的第 4 至 7 帧，验证清单使用另一场景的第 20 至 23 帧。两段都有真实的未来位置标签。两段只用于试通训练和评估流程。扩大实验时，直接把 `--image-root` 指向完整数据集。保留原始划分，按场景独立评估。

同目录下的 `first_window.json` 是另一段核对材料。它从包内六张照片所在的第 0 帧开始。补齐 `first_window_missing_images.txt` 的 18 张照片，能凑齐第 0 至 3 帧的四组图像。第 3 帧的左后相机比该帧参考时刻晚 70 微秒，因此严格时间测试会跳过这个窗口。可在 `pilot_windows.json` 查看上述两段通过时间检查的窗口标识。

## 数据规模与恒速对照

|划分|场景|关键帧|时间间隔合格的窗口|历史图像满足严格时间条件的窗口|
|---|---:|---:|---:|---:|
|训练|700|28,130|20,341|13,611|
|验证|150|6,019|4,363|2,897|

时间间隔合格指相邻参考时刻间隔在 0.35 至 0.65 秒之间。每个窗口使用连续四个历史时刻和之后八个时刻。四个历史时刻中，每台相机的曝光时间均不晚于该帧的车身参考时刻，窗口才标为 `causal_images=true`。此标志独立于图像文件是否已在磁盘上。

```bash
python scripts/baseline_velocity.py
python scripts/baseline_velocity.py --causal-only
```

恒速算法用当前和上一个参考时刻的位置差除以实际时间差，得到平面速度。然后用八个未来时刻各自的时间差外推位置。它只读索引，使用 Python 标准库。ADE 指每个窗口八个位置的平均距离误差，FDE 指第八个位置的距离误差。每个窗口在均值中的权重相同，窗口之间可以重叠。

|验证范围|窗口|ADE（米）|FDE（米）|
|---|---:|---:|---:|
|所有满足时间间隔的窗口|4,363|1.8464|4.2228|
|同时满足曝光时间条件的窗口|2,897|1.7746|4.0517|

这些结果测量的是等速外推。若只有部分图像，在训练模型评估输出中使用同一批齐图窗口的恒速指标做对照。

## 字段与坐标

- `frames.jsonl.gz` 每行一帧。键为 `token`。行中保留 `split`、`scene_token`、`frame_idx`、`timestamp_us`、`global_from_vehicle` 和 `speed_mps`。时刻单位为微秒。4×4 矩阵用于左乘齐次列向量。
- `cameras` 按六个 `CAM_*` 名称存储原图路径、曝光时刻、3×3 原图内参 `intrinsic` 和 4×4 `vehicle_from_camera`。以相机曝光时刻的车身位姿为中间量，把相机点变换到当前参考时刻的车身。图像缩放时需同步更新内参。
- `speed_mps` 是最近两个参考时刻的平面速度在当前车身前向的有符号分量。场景首帧没有上一帧，填 0。导航为未知。
- `windows.jsonl.gz` 每行一个预测时刻。键为第四个输入时刻的 `token`。行内有 `history`、`future`、`future_xy_m`、`future_dt_s`、`cv_velocity_xy_mps` 和 `causal_images`。位置以当前车身原点为基准，平面旋转使用当前航向角，x 向前、y 向左，单位为米。位移标签来自八个实测车身位姿。
- 逐帧标定来自相机与参考车身各自的位姿以及相机安装外参。转换式为 `inverse(global_from_ref_vehicle) @ global_from_vehicle_at_exposure @ vehicle_at_exposure_from_camera`。

## 来源与可重复导出

数据集作者为 nuScenes。此包从 OpenDriveLab 发布的 UniAD 索引提取上述字段，源版本为 `ea565f376a6998bade2bfc528d6b8d71590e73df`。已核验输入文件的 SHA-256，导出后每个场景都核对了帧编号和相邻链接。包内运行直接读取 JSON。复查源文件时可用脚本重新导出到新的空目录，输入只接受下列固定文件内容。[UniAD 索引原件](https://huggingface.co/OpenDriveLab/UniAD2.0_R101_nuScenes/tree/ea565f376a6998bade2bfc528d6b8d71590e73df/data) · [nuScenes 教程](https://www.nuscenes.org/tutorials/nuscenes_tutorial.html)

|文件名|SHA-256|
|---|---|
|nuscenes_infos_temporal_train.pkl|e0d727dbc6abe11781449ba840a193ada0d8ce178478c01b2f37815950b9ba57|
|nuscenes_infos_temporal_val.pkl|725eaabd9711a8a532f912393d5fa8fc57d0f9d0669da319c867d759eaf75550|

```bash
python scripts/export_uniad_index.py /data/uniad_source --out /tmp/new_nuscenes_index
python scripts/export_image_lists.py --manifest /tmp/new_nuscenes_index
python scripts/baseline_velocity.py --manifest /tmp/new_nuscenes_index --causal-only
```

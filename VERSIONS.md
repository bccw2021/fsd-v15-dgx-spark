# 版本管理

本仓库同时存在多条版本线。每条线的代码、文档、权重、数据和实验证据位置不同，但**目录不按版本物理拆分**——原因见第二节。版本归属以 `versions/registry.json` 为准，校验命令：

```
python3 -B scripts/check_versions.py
```

## 一、版本总表

| 版本 | 代码 | 文档 | 权重 | 数据 | 证据 | 状态 |
|---|---|---|---|---|---|---|
| **V1** | `V1/code` `V1/configs` | `V1/docs` `docs/Depth-Pro-2-*.html` `docs/NavDP-适配.md` | `V1/weights` | `V1/data` | `V1/manifests` `V1/SHA256SUMS` `V1/evaluation` | 已封存，`sha256sum -c` 可复算 |
| **MiniWorld 支线** | `scripts/miniworld_*.py` | `docs/miniworld-*.md` `docs/DepthPro2-UVE与MiniWorld结构详解.html` | `weights/miniworld` `weights/dinov3-vitl16` | 独立测试缓存 | `runs/miniworld-*`（7 个） | 已封存，被 V2 在线链路取代 |
| **V2** | `V2/` `V2/atlas_views/` | `V2/README.md` `docs/V2-*.md` `docs/V2-网络结构详解.html` | `weights/miniworld` `weights/dinov3-vitl16` `weights/navdp` `Depth Pro 2/models` | `data/` `samples/` | `V2/SHA256SUMS` `runs/v2-*`（40 个） | 在线运行中，`atlas_views` 为当前路径 |
| **V3** | `V3/` | [说明](V3/README.md) [数据](V3/DATA.md) [相机与权重对照](V3/revision/README.md) [转弯与检索](V3/turn/README.md) [三秒记忆](V3/memory/README.md) [车辆记忆](V3/visibility/README.md) [连续跟踪与提速](V3/continuity/README.md) [后四帧与遮挡](V3/late/README.md) [三维车辆与纹理](V3/occlusion/README.md) [入画与遮挡](V3/reentry/README.md) [官方 FlashRender 对照](V3/official/README.md) | `V3/weights.json` `weights/FlashRender` 与共用驾驶权重 | comma2k19 历史回放 | `runs/v3-flashrender-20261213` `runs/v3-control-20261213` `runs/v3-turn-20261213` `runs/v3-memory-20261213` `runs/v3-visibility-20261214` `runs/v3-continuity-20261214` `runs/v3-late-20261214` `runs/v3-occlusion-20261214` `runs/v3-reentry-20261214` `runs/v3-official-20261214` | 离线研究，保留 V2 服务 |
| **V4** | `V4/` 复用冻结的 V3 与驾驶分支 | [网络与训练](V4/README.md) [首轮](runs/v4-control-20261214/README.md) [分区域控制](V4/region/README.md) [区域实测](runs/v4-region-20261214/README.md) [自适应保护](V4/trace/README.md) [自适应验收](runs/v4-trace-20261214/README.md) [车辆恢复和加速](V4/recover/README.md) [车辆验收](runs/v4-recover-20261214/README.md) [分批推理](V4/stream/README.md) [V4.1-A 诊断](V4/diagnose/README.md) [V4.1-B 运动分离](V4/motion/README.md) [V4.1-C 三维运动与路面](V4/parallax/README.md) [C 对照](runs/v41c-depth-20261230/viewer/index.html) [B 对照](runs/v41b-motion-20261228/viewer/index.html) [逐帧实测](runs/v41-diagnose-20261228/README.md) [延迟复核](runs/v4-stream-20261221/README.md) | [依赖清单](V4/weights.json) 和 `fit/control.pt` | 单前视 comma2k19，首轮 32 窗，分区域 26 训、6 验，自适应冻结，47 个回放窗 | [逐帧对照](runs/v4-control-20261214/viewer/index.html) [附加对照](runs/v4-control-20261214/late-view/index.html) [区域对照](runs/v4-region-20261214/viewer/index.html) [车辆对照](runs/v4-trace-20261214/viewer/index.html) [新入画对照](runs/v4-recover-20261214/viewer/index.html) [47 窗耗时图](runs/v4-stream-20261221/timing.svg) [376 帧对照](runs/v41-diagnose-20261228/viewer/index.html) | 离线研究，未替换在线服务 |
| **共用** | `scripts/` `tests/` | `AGENTS.md` `README.md` `docs/DGX-SPARK.md` `docs/资料来源.md` `docs/FSD-V15-技术架构图解.html` | — | `data/README.md` | — | 随仓库维护 |

`V1/` 是自包含目录，`V2/` 只含代码。这个不对称是历史形成的，不是设计。

## 二、为什么不把目录按版本拆开

四个实测约束，任何一条都足以否掉物理搬迁：

1. **`runs/` 有 624 GB、65 个条目，且完全未纳入版本控制**（`git ls-files runs` 返回 0，`.gitignore` 里是 `/runs/`）。有 186 个 `.py`／`.sh`／`.json` 文件硬编码了 `runs/...` 路径，单是 `runs/comma-full-20261202` 就出现 3,992 次。移动即断链。
2. **`scripts/` 是扁平导入命名空间**，有 182 处同级导入（`import miniworld_runtime` 一类），`miniworld_runtime` 单独被 64 个文件导入。改成 `scripts/v2/` 会让全部导入失效。
3. **文档路径被硬编码**。`AGENTS.md` 写着"进入本目录后先读 `docs/DGX-SPARK.md`"；`scripts/build_miniworld_online_evidence.py:121` 的清单里写死了 `docs/DGX-SPARK.md`、`docs/资料来源.md`、`docs/FSD-V15-技术架构图解.html`；`scripts/report_miniworld_expanded.py:97` 写死了 `../../docs/miniworld-expanded-experiment.md`。
4. **封存目录用源文件哈希自证**。`runs/v2-atlas-views-20261209/code.sha256` 绑定 25 个源文件；改动其中任何一个（包括改路径）都会让 `sha256sum -c` 失败，证据作废。

所以采用「**路径不动、注册表归类**」：文件原地保留，`versions/registry.json` 记录每个版本对应哪些路径、每个实验属于哪个版本。查询和校验靠脚本，不靠目录结构。

V3 和 V4 各自保留代码、说明和权重清单。两者都依赖本机权重与实验缓存。V4 还直接复用 V3 源码。仅复制版本目录无法单独运行。

## 三、注册表结构

`versions/registry.json`：

| 键 | 内容 |
|---|---|
| `versions.<名>.paths` | 该版本的角色路径：`code` `training` `weights` `data` `docs` `evidence` `runs` |
| `versions.<名>.status` / `entry` / `verify` / `reproduce` | 状态、入口文件、自检命令、复现命令 |
| `documents` | `docs/` 下每个文件一行：归属版本 + 类型 |
| `experiments` | `runs/` 下每个目录一行：版本 + 分组 + 备注 |
| `pending_removal` | 待清理目录，存在时只提示、不判失败 |
| `ignored` | 不参与校验的本地缓存目录 |

校验脚本检查四件事：登记路径全部存在；`docs/` 无未登记文件；`runs/` 无未登记目录；每个版本的实验列表与实验的版本字段互相对得上。

## 四、新增内容的流程

**新实验**（不改代码结构）：

1. `runs/<主题>-<YYYYMMDD>/`，一个实验一个目录，名字不复用。
2. 目录内至少留 `README.md`（或 `PLAN.md` + `complete.json`）。
3. 在 `versions/registry.json` 的 `experiments` 里加一行，填 `version`、`group`、`note`。
4. 如果该实验有正式结论，同时把对应 `paths.runs` 加进 `versions.<版本>.paths.runs`。
5. `python3 -B scripts/check_versions.py` 必须通过。

**改已有封存实验的代码**：不要动封存目录。新建一个增量目录（形如 `-fine-ablation`），在里面写 `CODE-CHANGE.md` 说明改了哪个源文件、旧哈希是什么、改动前后的副本在哪。本轮 `runs/v2-atlas-fine-ablation/CODE-CHANGE.md` 是范例。

**新版本**应新建同名目录。列明所需的旧版和外部文件。在 `versions/registry.json` 中登记小写版本名，并在 `scripts/check_versions.py` 的 `VERSION_KINDS` 中加入该名称。

**新文档**：放 `docs/`，在 `documents` 里登记版本和类型，并在 `docs/INDEX.md` 的对应分组补一行。

## 五、当前已知缺口

- `runs/v2-atlas-fine-20261210/` 是误建的空目录（只有 `PLAN.md`），待删除。实际内容在 `runs/v2-atlas-fine-ablation/`。
- `docs/` 仍是扁平结构。`docs/INDEX.md` 按版本分组，但不移动文件——理由见第二节第 3 条。
- `runs/` 不纳入版本控制，因此实验目录本身没有 git 历史。注册表里的 `experiments` 是它唯一的版本化索引。

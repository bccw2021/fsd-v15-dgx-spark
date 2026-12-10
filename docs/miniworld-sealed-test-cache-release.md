# 封存测试缓存的显式释放接口

`scripts/prepare_miniworld_sealed_test_cache.py` 默认只核对 JSON 元数据，不读取测试 NPZ/PT、图像、未来标签值，不调用模型，不创建目录或链接。元数据曾访问的范围由原 `test-metadata-access-disclosure.json` 单独披露；不能称所有测试元数据始终未读。

默认命令：

```bash
.venvs/depth/bin/python scripts/prepare_miniworld_sealed_test_cache.py --metadata-only
```

没有显式 release 时返回 `pending_frozen_recipe_release`。这不是授权。实际编码只有 `--execute --release <文件>` 才可能执行；本入口从不生成 release 或替用户选定 recipe。外部调用使用 `validate_release(data_run, test_run, release)`，返回字典 `readiness`、`recipe`、`release_info`。该函数只读元数据，缺失或不合格的 release 抛异常。

## Release 字段

外部明确授权文件需要以下字段。以下是字段说明，不是可执行的授权文件：

| 字段 | 约束 |
|---|---|
| `schema` | `miniworld-sealed-test-cache-release-v1` |
| `status` | `authorized` |
| `test_cache_authorized` | JSON `true` |
| `frozen_recipe` | `{file, sha256}`，指向完整冻结 recipe |
| `sample_ids` | readiness 中 64 个 sample ID，严格保留其字典序，无增删或重复 |
| `encoder_identity_sha256` | 原 1056 条 train/dev cache 的 identity SHA |
| `test_run` | `runs/miniworld-optimize-20261207/sealed-test-final` |
| `source_sha256` | 下表九个键及精确 SHA，不接受缺少或多余键 |

`source_sha256` 的相对基准及固定键：

| 键 | 路径 |
|---|---|
| `readiness` | data-run 下 `sealed-test-metadata-readiness.json` |
| `metadata_disclosure` | data-run 下 `test-metadata-access-disclosure.json` |
| `optimization_contract` | data-run 下 `optimization-contract.json` |
| `manifest` | data-run 下 `data/manifest.json` |
| `original_cache_index` | data-run 下 `cache/index.json` |
| `reservation` | data-run 下 `data-reservation.json` |
| `cache_wrapper` | 项目下 `scripts/prepare_miniworld_sealed_test_cache.py` |
| `cache_prepare` | 项目下 `scripts/prepare_miniworld_optimize_cache.py` |
| `metadata_inspector` | 项目下 `scripts/inspect_miniworld_sealed_test_metadata.py` |

路径引用建议用项目相对路径。已知 `/work` 与本机项目绝对路径可映射到当前项目根；其他项目外路径、符号链接逃逸拒绝。

## Frozen recipe 字段

- `schema=miniworld-sealed-final-recipe-v1`，`status=frozen`。
- `candidate={path,sha256,step}`：必须与完整开发评估的实际 checkpoint 一致，读取权重文件只为 SHA，不反序列化。
- `algorithm={time:0.5,forward_calls:2,gaussian_noise:false,compiled_forward:true,rope_cache:false,lora_merged:false}`。
- `precision={vae:"bfloat16",channels_last_3d:true,fused_rms_silu_pairs:29,vae_scale:"float32"}`。开发证据必须同精度、同算法，且未启用 clone elision。
- `baselines=["repeat_current","frozen_base","incumbent"]`。
- `metrics={future_indices:[1,2,3,4,5,6,7,8],bootstrap_draws:10000,seed:17,speed_threshold_s:0.8}`。
- `source_sha256` 为项目相对源码路径到 SHA 的字典，至少包含本 wrapper、原 cache prepare、元数据 inspector、`evaluate_miniworld_sealed_test.py`、`miniworld_sealed_test_contract.py`、`miniworld_partitioned_residual_inference.py`。每一项都会对当前文件核验。
- `development_evidence={directory,results_sha256,audit_sha256,results_schema,audit_schema}`。`results_schema` 指 `results.plan.schema` / `plan.json.schema`，`audit_schema` 指独立审计 schema，精确匹配。

开发证据必须覆盖原索引的全部 32 个 dev ID。`results.status=complete`、`audit.status=passed`、`audit.windows=32`，审计必须绑定当前 results/plan/data/contract SHA。开发计划的所有源码 SHA 也逐项核验。以下事实必须同时成立，且与独立 `audit.recomputed` 相同：

- `development_quality_gate.baseline_passed` 三项全 true，`all_three_baselines_passed_on_dev=true`。
- `development_speed_diagnostic.threshold_s=0.8`、`fresh_windows=32`、`windows_below_threshold=32`、`all32_below_threshold=true`。
- 实际 `timing_seconds.generation_seconds` 的 P50 ≤ P95 ≤ 最大值 < 0.8 秒。

只有审计 status 通过但质量或速度门槛失败不能释放测试。原始 BF16 fast-dev 的速度失败，因此不满足此入口。最终测试总体结论仍由后续独立测试推理与审计决定，缓存完成不等于整体通过。

## 执行边界与恢复

通过 release 后，在任何创建动作前，用原 `encoder_identity` 重算源码、权重与运行时，必须与原 cache identity 字典完全相同。然后仅在 `sealed-test-final/data` 建立 `../data` 符号链接，保持原完整 manifest 字节与 SHA；使用原冻结 `prepare(... partitions={"test"}, reuse_run=None)` 生成独立 `sealed-test-final/cache/index.json`，严格 64 条、仅 test 分区。

原 1056 条 train/dev index 和原 manifest 在执行前后（包括异常路径）核验不可改变。恢复要求 `cache-release-plan.json` 与同一 release 完全一致；无计划的已有 cache、外部 cache 链接、非 test 条目拒绝。完成时再核验原 identity、UVE signature、64 个 ID、release 全部哈希，并保存 `cache-release-result.json`。

释放后的原编码器会读取测试的历史 RGB、当前 RGB、未来 RGB，并编码 future target latent。这是评估标签缓存，不是模型条件；本 wrapper 不进行推理或评分。完成后明确记录 `test_payload_still_unread=false`，不再声称测试内容未被打开。最终模型入口必须只将 allowlist 观察、独立 observed seed 与当前静止 prior 送入生成器。

"""Render completed, hash-linked expanded experiment records for local review."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
from html import escape
import json
from pathlib import Path


LABELS = {"repeat_current": "重复当前帧", "base": "原 MiniWorld", "correct": "正确 UVE 特征",
          "wrong": "错配 UVE 特征", "zero": "关闭 UVE 特征"}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    run = args.run
    read = lambda name: json.loads((run / name).read_text())
    metrics, summary, selected = read("evaluation/metrics.json"), read("paired-summary.json"), read("selection.json")
    training, cache = read("training/report-0-1000.json"), read("cache-audit.json")
    plan = read("experiment-plan.json")
    artifact_audit = read("artifact-audit.json")
    if artifact_audit["status"] != "passed":
        raise ValueError("Independent artifact audit did not pass")
    if metrics["status"] != "complete" or summary["input_sha256"] != digest(run / "evaluation/metrics.json"):
        raise ValueError("Incomplete or unlinked metric summary")
    if metrics["selection_sha256"] != digest(run / "selection.json"):
        raise ValueError("Selection record mismatch")
    if not all(c["latents_bitwise_equal"] and c["rgb_bitwise_equal"] for c in metrics["base_zero_checks"]):
        raise ValueError("Base/zero equivalence failed")
    for item in metrics["frames"]:
        if digest(run / "evaluation" / item["file"]) != item["sha256"]:
            raise ValueError("Saved RGB file mismatch")
    parts = summary["partitions"]
    eligible = summary["speed_optimization_eligible"]
    title = "单相机条件层对照：扩展实验已完成"
    conclusion = ("本轮通过预定的条件有效与静态基线门槛，可以继续单独测量速度优化。"
                  if eligible else "本轮未通过预定质量门槛，暂不进入速度优化。训练和五组对照均已完成。")
    blocks = [f"<h1>{title}</h1><p class='lead'>{conclusion}</p>",
              "<p>本报告是冻结 Depth Pro 2-S、MiniWorld 0.5B 与 Wan2.2 VAE，只训练 474,752 参数条件层的离线研究实验。"
              "单前视 RGB，256×448，10 Hz，每次预测 8 张未来画面（约 0.8 秒）。没有新增驾驶训练、虚拟视角或量产 FSD 结果。</p>",
              f"<div class='cards'><div><b>192 / 16 / 16</b>训练 / 验证 / 独立测试窗口</div>"
              f"<div><b>24 / 4 / 4</b>互不重叠的路线及录制日</div>"
              f"<div><b>1,000 步</b>本轮完整更新；选中第 {selected['selected_checkpoint']['step']} 步</div></div>"]
    blocks.append("<h2>两个模型的输入和输出</h2><table><thead><tr><th>模型</th><th>输入</th><th>输出 / 本轮用途</th></tr></thead><tbody>"
                  "<tr><td>Depth Pro 2-S</td><td>过去至当前的 4 张单前视 RGB，逐张输入，使用因果 KV 缓存；名义焦距</td>"
                  "<td>每帧 384×16×28 特征与深度图；最后历史特征送入新增条件层，深度未接受新监督</td></tr>"
                  "<tr><td>MiniWorld</td><td>当前 RGB 的 VAE latent、历史 UVE 特征、固定相机射线、配对噪声</td>"
                  "<td>3 个 latent，VAE 解码成当前重建 + 8 张未来 RGB；只有后 8 帧进入指标</td></tr></tbody></table>")
    blocks.append("<p class='note'>相机条件限制：重复单位 world-to-camera 位姿表示静止相机，与实际行车目标不匹配。"
                  "所有对照保持该条件一致；目前无法据此排除运动条件失配对画质的影响。内参为名义 EON 参数，未做逐帧标定。</p>")
    for part, title_part in (("test", "独立测试结果"), ("dev", "验证集结果（参与过检查点选择）")):
        p = parts[part]
        blocks.append(f"<h2>{title_part}</h2><p>{p['windows']} 个窗口、{p['routes']} 条路线。先逐窗平均未来帧，再等权平均路线。</p>"
                      "<table><thead><tr><th>条件</th><th>PSNR ↑</th><th>SSIM ↑</th><th>LPIPS-SqueezeNet ↓</th><th>生成 0.8 秒视频的耗时</th></tr></thead><tbody>")
        for mode, label in LABELS.items():
            v = p["route_equal_means"][mode]
            elapsed = "复制基线" if mode == "repeat_current" else f"{v['generation_seconds']:.3f} 秒"
            blocks.append(f"<tr><td>{label}</td><td>{v['psnr_db']:.3f}</td><td>{v['ssim']:.4f}</td><td>{v['lpips']:.4f}</td><td>{elapsed}</td></tr>")
        blocks.append("</tbody></table>")
    blocks.append("<p>耗时包括采样与流式 VAE 解码，不含模型加载、UVE、初始图编码、文件读写或 CPU 指标。"
                  "设备为 NVIDIA GB10，GPU 与其他任务共享。它不是端到端延迟。</p>")
    blocks.append("<h2>条件是否有用</h2><p>差值均为“正确条件 − 对照”。LPIPS 越小越好，SSIM 越大越好。"
                  "95% 区间对完整路线做 10,000 次配对 bootstrap；只有 4 条测试路线，区间仍不稳定。</p>"
                  "<table><thead><tr><th>对照</th><th>指标</th><th>均值差</th><th>95% 路线区间</th><th>预定门槛</th></tr></thead><tbody>")
    for c in summary["gate"]["criteria"]:
        low, high = c["route_bootstrap_95pct"]
        blocks.append(f"<tr><td>{LABELS[c['comparator']]}</td><td>{escape(c['metric'])}</td>"
                      f"<td>{c['correct_minus_comparator']:+.5f}</td><td>[{low:+.5f}, {high:+.5f}]</td><td>{'通过' if c['passed'] else '未通过'}</td></tr>")
    blocks.append("</tbody></table><p>通过条件门槛还不够：正确条件必须同时在 LPIPS 与 SSIM 上优于重复当前帧，才进入速度优化。"
                  "PSNR、训练损失或速度不能替代此质量判断。此后不能根据这批测试结果调参，再将其称作独立测试。</p>")
    blocks.append("<h2>固定样例</h2><p>各集合按 sample ID 排序的第一窗，选择与画质指标无关。视频为观看用压缩文件，指标来自无损帧。</p>")
    for part, sid in metrics["preview_sample_ids"].items():
        blocks.append(f"<h3>{'独立测试' if part == 'test' else '验证'} · {escape(sid)}</h3><div class='videos'>")
        for mode, label in (("truth", "真实后续视频"), *LABELS.items()):
            blocks.append(f"<figure><figcaption>{label}</figcaption><video controls muted loop preload='metadata' src='evaluation/{escape(sid)}-{mode}.mp4'></video></figure>")
        blocks.append(f"</div><details><summary>查看 0 / 0.4 / 0.8 秒的对照图</summary><img src='evaluation/{escape(sid)}-comparison.jpg' alt='固定窗口六组画面对照'></details>")
    blocks.append("<h2>检查点与核验</h2><table><thead><tr><th>更新步数</th><th>验证 LPIPS</th><th>选择</th></tr></thead><tbody>")
    for c in selected["candidates"]:
        chosen = "选中" if c["step"] == selected["selected_checkpoint"]["step"] else ""
        blocks.append(f"<tr><td>{c['step']}</td><td>{c['dev_route_equal_lpips']:.6f}</td><td>{chosen}</td></tr>")
    blocks.append(f"</tbody></table><p>训练用时 {training['elapsed_seconds']/60:.2f} 分钟；无恢复，完整完成 1,000 次更新。"
                  f"缓存逐文件哈希验证 {cache['cache_files_verified']} 个；全部首帧 VAE 独立编码检查误差为 {cache['max_vae_seed_error']:g}。"
                  f"全部 {len(metrics['base_zero_checks'])} 个评价窗口的 base / zero latent 与 RGB 完全一致。</p>")
    links = [("experiment-plan.json", "固定实验预算"), ("data-complete-audit.json", "原始数据审计"), ("cache-audit.json", "缓存核验"),
             ("training/report-0-1000.json", "训练配置、命令与环境"), ("checkpoint-audit-250.json", "检查点独立审计"),
             ("validation.json", "37 项 CPU 检查"), ("artifact-audit.json", "最终产物与指标独立复算"), ("selection.json", "检查点选择"),
             ("evaluation/metrics.json", "逐帧指标、配对种子、来源"), ("paired-summary.json", "完整路线统计与门槛"),
             ("../../docs/miniworld-expanded-experiment.md", "实验说明")]
    blocks.append("<p>" + " · ".join(f"<a href='{p}'>{label}</a>" for p, label in links) + "</p>")
    style = """body{max-width:1120px;margin:40px auto;padding:0 24px;font:16px/1.65 system-ui,sans-serif;color:#18232d;background:#f7f9fb}h1{font-size:30px;line-height:1.3}h2{margin-top:36px}p{max-width:1000px}.lead{font-size:20px;font-weight:600}.cards{display:flex;gap:16px;flex-wrap:wrap}.cards>div{background:white;border:1px solid #dbe3e9;border-radius:10px;padding:18px;flex:1;min-width:220px}.cards b{display:block;font-size:24px}table{width:100%;border-collapse:collapse;background:white;font-variant-numeric:tabular-nums}td,th{border-bottom:1px solid #dbe3e9;padding:10px;text-align:left}th{background:#e9eff5}.note{border-left:4px solid #c18929;background:#fff8e9;padding:14px}.videos{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:14px}figure{margin:0}video{width:100%;background:#111}img{width:100%;height:auto}a{color:#155ea8}details{margin:16px 0}figcaption{font-weight:600}summary{cursor:pointer}"""
    html = f"<!doctype html><html lang='zh-CN'><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'><title>{title}</title><style>{style}</style><body>{''.join(blocks)}</body></html>"
    (run / "report.html").write_text(html)
    completion = {"status": "quality_experiment_complete", "created_utc": datetime.now(timezone.utc).isoformat(),
                  "trained_updates": 1000, "windows": plan["windows"], "routes": plan["routes"],
                  "selected_step": selected["selected_checkpoint"]["step"], "speed_optimization_eligible": eligible,
                  "speed_optimization_status": "eligible_pending_separate_measurement" if eligible else "not_started_quality_gate_failed",
                  "test_means": parts["test"]["route_equal_means"], "report_sha256": digest(run / "report.html"),
                  "evidence_sha256": {name: digest(run / name) for name, _ in links if not name.startswith("..")}}
    (run / "completion.json").write_text(json.dumps(completion, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"report": str(run / "report.html"), "speed_optimization_eligible": eligible}, ensure_ascii=False))


if __name__ == "__main__":
    main()

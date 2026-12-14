"""Render a portable Chinese report after V3.evaluate and V3.viewer. No network or GPU."""
from __future__ import annotations

import argparse
import base64
from html import escape
from math import ceil, isclose
from pathlib import Path
from statistics import mean

from .evaluate import ARMS, by_route, read, require, sha, snapshot, summarize
from .viewer import build as verify_viewer

NAMES = {"V3": "V3", "I": "V2 I", "repeat": "重复截止帧", "real": "实拍"}
COLORS = {"V3": "#70e4cb", "I": "#aabaff", "repeat": "#ffc67a"}
GROUPS = {"curves": "弯道", "original": "常规", "all": "全部"}


def table(headers, rows):
    head = "".join(f'<th scope="col">{s}</th>' for s in headers)
    body = "".join(f'<tr><th scope="row">{name}</th>' + "".join(f"<td>{x}</td>" for x in values)
                   + "</tr>" for name, *values in rows)
    return f'<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def link(key, frame=8):
    # Keys already verified by viewer.build against the frozen replay index.
    return f'<a href="viewer.html#case={key}&amp;t={frame}">{escape(key)} ↗</a>'


def pair(x, y):
    return f"{x:.3f} / {y:.3f}"


def time_series(rows):
    """At each horizon weight the routes equally, even when they contain different window counts."""
    routes = by_route(rows)
    return {a: [mean(mean(w["images"][a]["frames"][i]["lpips"] for w in group)
                     for group in routes.values()) for i in range(8)] for a in ARMS}


def chart(label, group, curves, ceiling):
    ticks = [f"+{i/10:.1f}" for i in range(1, 9)]
    svg = []
    for j in range(5):
        y = 18 + j * 44
        svg.append(f'<path d="M52 {y} H508" stroke="#35404d"/>'
                   f'<text x="44" y="{y+4}" text-anchor="end">{ceiling*(4-j)/4:.2f}</text>')
    points = [55 + j * 64 for j in range(8)]
    for x, name in zip(points, ticks):
        svg.append(f'<text x="{x}" y="216" text-anchor="middle">{name}</text>')
    values = []
    for arm, dash in zip(ARMS, ["none", "8 4", "3 4"]):
        series = curves[arm]
        expected = group["route_mean"]["images"][arm]["lpips"]
        require(isclose(mean(series), expected, abs_tol=1e-8), f"{label} {arm} LPIPS aggregation")
        coords = [(x, 194-v/ceiling*176) for x, v in zip(points, series)]
        path = " ".join(f"{x},{y:.2f}" for x, y in coords)
        svg.append(f'<polyline points="{path}" fill="none" stroke="{COLORS[arm]}" '
                   f'stroke-dasharray="{dash}" stroke-width="2.7"/>')
        for (x, y), t, v in zip(coords, ticks, series):
            svg.append(f'<circle cx="{x}" cy="{y:.2f}" r="3.8" fill="{COLORS[arm]}">'
                       f'<title>{NAMES[arm]} · {t} 秒 · {v:.5f}</title></circle>')
        values.append([NAMES[arm], *[f"{x:.4f}" for x in series]])
    return f"""<figure><figcaption>{label} <span>{group["n_windows"]} 窗 · {group["n_routes"]} 条行程</span></figcaption>
    <svg viewBox="0 0 536 230" role="img" aria-label="{label}各时刻的 LPIPS">{''.join(svg)}</svg>
    <details><summary>逐帧读数（秒）</summary>{table(["模型", *ticks], values)}</details></figure>"""


def verdict(groups, mismatch, fixture):
    curves = groups.get("curves")
    if curves is None:
        return "<h2>尚无弯道结果</h2>"
    images, motion = curves["route_mean"]["images"], curves["motion"]["route_mean"]
    lp = images["V3"]["lpips"] - images["I"]["lpips"]
    ss = images["V3"]["ssim"] - images["I"]["ssim"]
    gap = None if not motion else motion["V3"]["tracking_mae_deg"] - motion["I"]["tracking_mae_deg"]
    if fixture:
        title = "仅检查版式 · V3 栏复用 V2 I，未测 FlashRender"
    elif groups["all"]["n_windows"] != 47:
        title = "部分窗口已评分，完整对照尚未完成"
    elif mismatch:
        title = "驾驶输入或输出存在差异，无法单独归因于渲染器"
    elif gap is None:
        title = "无共同有效的弯道跟踪结果，三项条件无法完整判定"
    elif lp < 0 and ss >= 0 and gap <= 0:
        title = "弯道画质与跟随误差均达到预设条件"
    else:
        title = "弯道对照未通过预设条件"
    parts = []
    for name, value, goal, ok in [
        ("LPIPS", lp, "降低", lp < 0),
        ("SSIM", ss, "不降低", ss >= 0),
        ("跟随误差", gap, "不增加", gap is not None and gap <= 0),
    ]:
        number = "未测" if value is None else f"{value:+.4f}" + ("°" if name == "跟随误差" else "")
        parts.append(f'<div>{name}　<span>要求{goal}</span><strong class="{"good" if ok else "warn"}">{number}</strong></div>')
    return f"""<h2>{title}</h2><p>弯道组差值为 V3 减 V2 I。判定使用未舍入读数，耗时单列。</p>
        <div class="delta">{''.join(parts)}</div>"""


def example(root, rows):
    worst = max(rows, key=lambda w: w["images"]["V3"]["mean"]["lpips"])
    key, imgs = worst["key"], worst["images"]
    i = max(range(8), key=lambda j: imgs["V3"]["frames"][j]["lpips"])
    panels = []
    for arm in ("real", *ARMS):
        path = root / "viewer-images" / key / f"{arm}-{i+1}.png"
        encoded = base64.b64encode(path.read_bytes()).decode("ascii")
        metric = "" if arm == "real" else f' · {imgs[arm]["frames"][i]["lpips"]:.4f}'
        panels.append(f'<div><img alt="{NAMES[arm]}" src="data:image/png;base64,{encoded}">{NAMES[arm]}{metric}</div>')
    return f"""<h3>V3 感知距离最大的窗口　{link(key, i+1)}</h3>
      <p>按 V3 的 8 帧平均 LPIPS 排序，该窗为 {imgs["V3"]["mean"]["lpips"]:.4f}。
      下图取窗内 V3 距离最大的一帧（+{(i+1)/10:.1f} 秒），各列标出同一时刻相对实拍的 LPIPS。</p>
      <div class="sample">{''.join(panels)}</div>"""


def results(groups, rows, root, fixture):
    series = {name: time_series(items) for name, items in rows.items() if name != "all"}
    ceiling = max(.1, ceil(10 * max(max(y) for x in series.values() for y in x.values())) / 10)
    charts = "".join(chart(GROUPS[g], groups[g], curves, ceiling) for g, curves in series.items())
    legend = "".join(f'<b style="color:{COLORS[a]}">{mark} {NAMES[a]}</b>'
                     for a, mark in zip(ARMS, ["━━", "━ ━", "┄┄"]))
    quality, drive, flow, timing = [], [], [], []
    for g, group in groups.items():
        n, routes = group["n_windows"], group["n_routes"]
        name = GROUPS[g]
        stats, motion = group["route_mean"], group["motion"]
        for arm in ARMS:
            m = stats["images"][arm]
            quality.append([f"{name} · {NAMES[arm]}", f"{n} / {routes}", f'{m["lpips"]:.4f}',
                            f'{m["ssim"]:.4f}', f'{m["psnr_db"]:.2f}', f'{m["mae"]:.2f}'])
        t = stats["trajectory"]["V3"]
        ref = stats["trajectory"]["I"]
        drive.append([name, pair(t["top1_ADE_m"], t["top1_FDE_m"]), pair(ref["top1_ADE_m"], ref["top1_FDE_m"]),
                      pair(t["baseline_ADE_m"], t["baseline_FDE_m"]),
                      pair(t["oracle_minADE_m"], t["oracle_FDE_at_minADE_m"]), f'{t["oracle_minFDE_m"]:.3f}'])
        cam = stats["camera"]["V3"]
        common = motion["route_mean"]
        flow.append([name, f'{cam["xy_m"]:.3f}', f'{cam["yaw_deg"]:.3f}',
                     f'{motion["valid_windows"]}/{n} 窗 · {motion["valid_routes"]}/{routes} 行程',
                     *[f'{common[a]["tracking_mae_deg"]:.3f}' if common else "未测" for a in ARMS]])
        lat = group["latency_s"]["V3"]
        timing.append([name, n, f'{lat["median"]:.3f}', f'{lat["p95"]:.3f}'])
    failures = []
    for arm, keys in groups["all"]["motion"]["failed_keys"].items():
        failures.append(f'<li>{NAMES[arm]}　{len(keys)} 窗　' + "　".join(map(link, keys)) + "</li>")
    runtime = "测试副本不报告 V3 耗时。" if fixture else table(["范围","窗口","中位数（秒）","P95（秒）"], timing)
    return f"""
    <section><h2>未来画面与实拍相差多少</h2>
    <p>横轴为截止后秒数，纵轴为 LPIPS 感知距离，无量纲，越低越好。各组共用刻度。每个时刻先在同一行程内平均，再对行程等权。</p>
    <div class="legend">{legend}</div><div class="charts">{charts}</div>
    <h3>画质汇总</h3><p>每窗只计 +0.1 至 +0.8 秒的 8 帧，排除当前重建。重复基线固定使用截止实拍。
    先求帧均值，再求同行程窗口均值，最后对行程等权。全部行程重新合并计算。RGB 色差为三通道平均绝对差，单位为 0 至 255 色阶。箭头表示更好方向。</p>
    {table(["范围 · 方法","窗 / 行程","LPIPS ↓","SSIM ↑","PSNR（dB）↑","RGB 色差 ↓"], quality)}
    {example(root, rows["all"])}</section>
    <section><h2>驾驶轨迹与恒速基线</h2>
    <p>斜线两侧依次为平均位移误差 ADE 和终点误差 FDE，单位米。模型从三条轨迹中选择得分最高的一条，每 0.5 秒采样，至 4 秒。
    恒速基线沿截止时刻的 CAN 车速直行。相机原点，x 向前，y 向左。</p>
    {table(["范围","V3 首选","V2 I 首选","恒速","V3 最小 ADE / 对应 FDE","V3 最小 FDE"], drive)}
    <p>最后两列用实拍定位真值挑选，仅诊断候选覆盖率。最小 ADE 与最小 FDE 可以来自不同候选。</p></section>
    <section><h2>相机请求与画面跟随</h2>
    <p>前两项为全部窗口内 V3 相机请求对融合定位的误差。后三项为光流估计转角与各自请求的平均绝对差，重复基线使用 V3 请求。
    均取未来 0.8 秒内的 8 帧，右转为正。</p>
    {table(["范围","位置（米）","朝向（°）","共同有效跟踪","V3（°）","V2 I（°）","重复（°）"], flow)}
    <p>背景跟踪从各自的第零帧开始。仅实拍和三种方法全程有效的窗口参与跟随误差统计。跟踪失败仍计入画质，以下失败窗口可重叠。</p>
    <ul>{"".join(failures)}</ul></section>
    <section><h2>V3 单窗耗时</h2>
    <p>按窗口统计 result.json 的 seconds.total，含读取观测、编码、驾驶和渲染。模型加载、结果写盘与页面播放均在计时区间外。
    V2 I 的计时边界可能不同。</p>{runtime}</section>"""


def controls(root, summary):
    path = root / "verification.json"
    if not path.is_file():
        return ""
    check = read(path)
    require(check["windows"] == summary["n_windows"] and check["timing"]["total"]["median"]
            == summary["latency_s"]["V3"]["median"], "verification and scores disagree")
    changes = []
    names = {"main": "主回放", "without_feature": "校正时屏蔽 UVE", "geometry_only": "去掉全部校正",
             "reverse_yaw": "反向转角"}
    for key, arms in check["paired_controls"].items():
        require(key in summary["keys"], "missing control window")
        expected = next(w for w in summary["windows"] if w["key"] == key)["images"]["V3"]["mean"]
        require(all(isclose(value, arms["main"]["vs_real"][metric], abs_tol=1e-6)
                    for metric, value in expected.items()), "control scores differ from main replay")
        for arm, name in names.items():
            item = arms[arm]
            yaw = item["angles_deg"]
            changes.append([link(key) if arm == "main" else key, name, f'{item["rgb_change"]:.2f}',
                            f'{item["request_deg"]:+.2f}', "未测" if yaw is None else f"{yaw[-1]:+.2f}",
                            "无对应实拍" if arm == "reverse_yaw" else f'{item["vs_real"]["lpips"]:.4f}'])
    return f"""<section><h2>固定噪声下的两窗干预</h2>
    <p><a href="verification.json">配对核验</a>记录 {check["shared_feature_matches"]}/{check["windows"]} 窗驾驶与生成分支共享截止特征。
    下表比较干预后画面相对主回放的平均 RGB 变化，以及 +0.8 秒的请求和画面跟踪转角。右转为正。
    画面变化只能说明输出受该条件影响，两窗结果不足以估计普遍收益。反向请求没有对应的实拍真值。</p>
    {table(["窗口","条件","RGB 变化（色阶）","请求（°）","跟踪（°）","8 帧 LPIPS"], changes)}</section>"""


def evidence(root, summary, mismatch, fixture):
    audit = root.parent / "data_audit.json"
    overlap = "历史数据使用范围尚未核验。"
    if audit.is_file():
        d = read(audit)["groups"]
        original, curves = d["original"]["prior"], d["curves"]["prior"]
        overlap = f"""<a href="../data_audit.json">完整样本审计</a>覆盖 {d["replay"]["windows"]} 个预定回放窗。
        常规组有 {original["road_train"]["same_cutoff"]} 窗与旧驾驶训练截止帧相同，
        {original["calibration_train"]["same_cutoff"]} 窗与标定训练截止帧相同。
        弯道组有 {curves["road_val"]["same_cutoff"]} 窗与旧驾驶验证截止帧相同，
        其中 {curves["road_selection"]["same_video"]} 窗与检查点选择集同视频，{curves["road_selection"]["same_cutoff"]} 窗同截止帧。
        V3 适配器的 {d["train"]["windows"]} 个训练窗、{d["dev"]["windows"]} 个开发窗与预定回放按行程、日期、视频分开。"""
    match = "、".join(map(link, sorted(mismatch))) if mismatch else "所有已评分窗口均一致"
    env = summary["environment"]
    device = ""
    if (root / "model.json").is_file() and not fixture:
        model = read(root / "model.json")
        device = (f'<a href="model.json">推理环境</a>　{escape(model["device"])} · Python {escape(model["python"])}'
                  f' · PyTorch {escape(model["torch"])} · CUDA {escape(model["cuda"])}<br>')
    return f"""<section><h2>证据范围与限制</h2>
    <p>{overlap}</p>
    <p>这些历史窗口只支持回归对照，不能据此估计全新行程的泛化能力。V3 与 V2 I 核对三候选、评分、首选、相机、朝向、联合驾驶与共享特征。
    {"差异窗口为" if mismatch else ""}{match}。</p>
    <p>本页记录独立研究原型的单前视离线回放，未评估深度精度、线上性能或特斯拉量产 FSD。</p>
    <p>{device}评分环境　{escape(env["device"])} · Python {escape(env["python"])} · NumPy {escape(env["numpy"])}
    · PyTorch {escape(env["torch"])} · OpenCV {escape(env["opencv"])} · {escape(summary["lpips"]["name"])}
    {escape(summary["lpips"]["package_version"])}</p>
    <p><a href="scores.json">逐窗评分与来源</a>　SHA-256　<code>{sha(root / "scores.json")}</code></p>
    <details><summary>在项目根目录复核评分及页面</summary>
    <pre>r=runs/v3-flashrender-20261213/{escape(root.name)}
python3 -B -m V3.evaluate "$r" --check
python3 -B -m V3.viewer "$r" --check
python3 -B -m V3.report "$r" --check</pre></details>
    </section>"""


STYLE = """
:root{color-scheme:dark;--fg:#f2f5f8;--hint:#b6c4d4;--edge:#313d4a;--teal:#70e4cb;--panel:#191f27}
*{box-sizing:border-box}body{margin:0;background:#101419;color:var(--fg);font:15px/1.65 system-ui,"Noto Sans CJK SC",sans-serif;font-variant-numeric:tabular-nums}
main{width:min(1160px,94%);margin:32px auto 70px}header,.legend,figcaption{display:flex;gap:12px;align-items:center;justify-content:space-between;flex-wrap:wrap}
a{color:var(--teal);text-underline-offset:4px}header a{text-decoration:none;border-radius:6px;background:var(--teal);padding:9px 16px;color:#102b27;font-weight:700}
h1,h2,h3,figure,p{margin:0}h1{font-size:clamp(25px,3.3vw,36px);letter-spacing:-.025em}
h2{font-size:clamp(19px,2.1vw,24px)}h3{font-size:18px;margin:24px 0 6px}
p{margin:6px 0 12px;color:var(--hint);max-width:95ch}span{font-size:14px;color:var(--hint)}
aside{margin-top:16px;padding:18px 22px;background:var(--panel);border-left:3px solid var(--teal)}
.delta,.charts,.sample{display:grid;gap:16px;grid-template-columns:repeat(3,minmax(0,1fr))}
.delta div{border-top:1px solid var(--edge);padding-top:12px}.delta strong{display:block;font-size:26px}
.good{color:var(--teal)}.warn{color:#ffc67a}section{margin-top:28px;padding-top:25px;border-top:1px solid var(--edge)}
aside+section{padding-top:0;border:none}.legend{justify-content:flex-start;gap:10px 24px;margin:12px 0}
.charts{grid-template-columns:1fr 1fr}figure{min-width:0;background:var(--panel);padding:14px;border-radius:8px}
figcaption{font-weight:700;font-size:18px}figcaption span{font-weight:400}
svg{display:block;width:100%;margin:8px auto}text{font-size:14px;fill:var(--hint)}
summary{cursor:pointer;color:var(--hint);font-size:14px}.scroll{overflow:auto}
table{width:100%;border-collapse:collapse;font-size:14px;white-space:nowrap}
th,td{font-weight:450;text-align:right;padding:9px 14px;border-bottom:1px solid var(--edge)}
th:first-child{text-align:left}thead{background:#222c37;color:#dce6f0}tbody tr:hover{background:#24313c}
.sample{grid-template-columns:repeat(4,minmax(0,1fr));gap:10px}.sample div{color:var(--hint);font-size:14px}
img{display:block;width:100%;border-radius:5px;margin-bottom:4px}
li,code{overflow-wrap:anywhere}li{margin:4px 0;color:var(--hint)}code{font-size:12px}
pre{font-size:13px;overflow:auto}
@media(max-width:830px){.charts{grid-template-columns:1fr}.sample{grid-template-columns:repeat(2,1fr)}}
@media(max-width:580px){body{font-size:14px}main{margin-top:14px}aside{padding:12px}.delta{gap:4px;grid-template-columns:1fr}
.delta div{display:flex;align-items:center;gap:6px;padding-top:4px}.delta strong{margin-left:auto;font-size:18px}
figure{padding:8px}th,td{padding:7px 9px}.legend{font-size:13px;gap:8px}span{font-size:13px}}
"""


def build(root: Path, *, check=False):
    s = read(root / "scores.json")
    require(s["files_sha256"] == snapshot(root), "scores.json refers to a different replay")
    verify_viewer(root, check=True)
    rows = {}
    for key in ("curves", "original"):
        group = [w for w in s["windows"] if w["key"].startswith("curve-") == (key == "curves")]
        if group:
            rows[key] = group
    rows["all"] = s["windows"]
    groups = {g: summarize(w) for g, w in rows.items()}
    for g, values in groups.items():
        original = s if g == "all" else s["groups"][g]
        require(all(original[k] == v for k, v in values.items()), f"stale {g} summary")
    require(sorted(s["keys"]) == sorted(s["files_sha256"]), "score key mismatch")
    fixture = read(root / s["keys"][0] / "result.json").get("viewer_test_copy", False)
    mismatch = {w["key"] for w in rows["all"] if not all(w["matches_I"].values())}
    header = "测试副本 · V3 未测" if fixture else "FlashRender · 前视回放"
    html = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{header}</title><style>{STYLE}</style></head><body>
<main><header><div><h1>{header}</h1>
<span>V3　·　comma2k19 历史回归　·　{s["n_windows"]} 窗　·　{s["n_routes"]} 条行程　·　{s["future_frames"]} 个未来时刻　·　448 × 256　·　种子 {s["protocol"]["seed"]}</span></div>
<a href="viewer.html">打开五图对照 ↗</a></header>
<aside>{verdict(groups,mismatch,fixture)}</aside>
{results(groups,rows,root,fixture)}
{controls(root,s) if not fixture else ""}
{evidence(root,s,mismatch,fixture)}
</main></body></html>
"""
    path = root / "report.html"
    require(not path.is_symlink(), "linked report destination")
    if check:
        require(path.read_text(encoding="utf-8") == html, "report differs from scores")
    else:
        path.write_text(html, encoding="utf-8")
    print(path, s["n_windows"], "windows", s["n_routes"], "routes")
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay", type=Path)
    parser.add_argument("--check", action="store_true", help="Verify without writing")
    args = parser.parse_args()
    build(args.replay, check=args.check)

"""Small metadata-only evidence inventory; never decodes RGB or loads a model.

Public lookup outcomes are the recorded 2026-12-08 browser checks, not new
network requests made by this script. ZIP central directories are inspected,
but compressed video/pose/CAN payloads are not read. Existing runs stay read-only.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'runs/miniworld-verified-online-20261208'
OPT = 'runs/miniworld-optimize-20261207/'
REVISION = '78813c0c78c52db1443a0a4e974b5d0fc5a7534d'
VIDEO_MANIFESTS = [
    'runs/miniworld-single-20261207/data-pilot/manifest.json',
    'runs/miniworld-expanded-20261207/data-pilot/manifest.json',
    'runs/miniworld-expanded-20261207/data-complete/manifest.json',
    'runs/miniworld-motion-20261207/data/manifest.json',
    OPT + 'data/manifest.json',
]
LOOKUPS = [
    ('tesla_product_post', 'https://x.com/TeslaSI/status/2124229673056113100', '无法访问', '浏览工具不能读取原帖；不据此判断是否公开。'),
    ('tesla_engineering_post', 'https://x.com/aelluswamy/status/2124229978560835880', '无法访问', '浏览工具不能读取原帖；架构细节待核实。'),
    ('tesla_shared_features_post', 'https://x.com/elonmusk/status/2124458557525397780', '无法访问', '包内图解引用的共享特征原帖，本次不能独立核实。'),
    ('tesla_support', 'https://www.tesla.com/support/fsd', '可访问', '产品支持页说明需要驾驶员监督；不能证明图解中的网络参数和帧率。'),
    ('tesla_webcast', 'https://ir.tesla.com/webcast-2026-10-21', '仅页面标题可读', '可读会议标题，嵌入视频的技术内容未核实。'),
    ('depthpro2', 'https://github.com/apple-aiml-research/ml-depth-pro-2', '可访问', '作者官方仓库；本地冻结版本由源码和权重哈希另行绑定。'),
    ('comma', 'https://github.com/commaai/comma2k19', '可访问', '官方数据说明含道路视频、CAN及相机位姿。官方简介2019段与本地快照2035段分别记录。'),
    ('miniworld', 'https://github.com/zhao-yian/MiniWorld', '可访问', '作者README说明块因果Video DiT、Rectified Flow和动作/位姿条件。'),
    ('ssim', 'https://ece.uwaterloo.ca/~z70wang/research/ssim/', '可访问', '作者页面说明两幅图像的结构相似性；本地实现参数需以评估契约为准。'),
    ('lpips', 'https://github.com/richzhang/PerceptualSimilarity', '可访问', '作者README说明LPIPS数值越低，感知距离越小。'),
]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()


def day(route):
    value = route.split('|', 1)[1][:10]
    datetime.strptime(value, '%Y-%m-%d')
    return value


def scope(routes):
    routes = sorted(set(routes))
    days = sorted({day(r) for r in routes})
    return {'route_count': len(routes), 'day_count': len(days), 'routes': routes, 'days': days}


def common_unexposed(inventory, exposed_routes, exposed_days):
    """An unseen route on a previously exposed day is not a fresh holdout."""
    return scope(r for r in inventory if r not in exposed_routes and day(r) not in exposed_days)


def partition(row):
    return row.get('eval_partition', row.get('partition', row['split']))


def candidate_identity(value):
    path = value['path']
    if path.startswith('/work/'):
        path = path[len('/work/'):]
    elif path.startswith(str(ROOT) + '/'):
        path = path[len(str(ROOT)) + 1:]
    return {'path': path, 'sha256': value['sha256'], 'step': value['step']}


def literal(path, name):
    for node in ast.parse(Path(path).read_text()).body:
        if isinstance(node, ast.Assign) and any(isinstance(x, ast.Name) and x.id == name for x in node.targets):
            return ast.literal_eval(node.value)
    raise ValueError('Missing source literal: ' + name)


def archive_inventory(snapshot):
    records, archives = [], []
    required = ('video.hevc', 'global_pose/frame_times', 'processed_log/CAN/speed/t', 'processed_log/CAN/speed/value')
    for path in sorted((snapshot / 'raw_data').glob('*.zip')):
        with zipfile.ZipFile(path) as z:
            entries = z.infolist()
            names = {x.filename for x in entries}
            central = [(x.filename, x.file_size, x.compress_size, x.CRC) for x in entries]
            archives.append({'path': str(path), 'bytes': path.stat().st_size,
                             'central_directory_metadata_sha256': hashlib.sha256(json.dumps(central, separators=(',', ':')).encode()).hexdigest()})
            for name in sorted(names):
                if name.endswith('/video.hevc'):
                    folder = str(Path(name).parent)
                    records.append({'route': Path(name).parts[1], 'folder': folder,
                                    'archive': path.name, 'observation_members_present': all(folder + '/' + x in names for x in required)})
    if not records:
        raise ValueError('No local ZIP central directories found; no downloads allowed')
    if len({x['folder'] for x in records}) != len(records):
        raise ValueError('Duplicate source folders require explicit review')
    return records, archives


def build(root=ROOT, out=OUT, snapshot=None):
    root, out = Path(root), Path(out)
    if out.resolve() != (root / 'runs/miniworld-verified-online-20261208').resolve():
        raise ValueError('This builder only writes its new verified-online run')
    if any((out / n).exists() for n in ('evidence.json', 'data-independence.json')):
        raise FileExistsError('Evidence exists; preserve it and review before rebuilding')
    hashes = {}
    def read(name):
        p = root / name
        hashes[name] = sha(p)
        return json.loads(p.read_text())
    for name in ('README.md', 'docs/DGX-SPARK.md', 'data/README.md', 'docs/资料来源.md',
                 'docs/FSD-V15-技术架构图解.html', 'scripts/build_miniworld_online_evidence.py',
                 'scripts/miniworld_online_source.py', 'scripts/miniworld_live_driver.py',
                 'scripts/run_miniworld_online.py', 'scripts/prepare_comma_pilot.py',
                 'scripts/depthpro2_streaming_uve.py'):
        hashes[name] = sha(root / name)
    if snapshot is None:
        bases = (Path('/cache'), Path.home() / '.cache/huggingface/hub')
        snapshot = next((b / 'datasets--commaai--comma2k19/snapshots' / REVISION for b in bases
                         if (b / 'datasets--commaai--comma2k19/snapshots' / REVISION).is_dir()), None)
    if snapshot is None:
        raise FileNotFoundError('Existing comma2k19 snapshot is required')
    records, archives = archive_inventory(Path(snapshot))
    inv_routes = {x['route'] for x in records}
    preparation = read('runs/comma-full-20261202/data/preparation.json')
    recorded_inventory = read('runs/data-audit-20261201/comma-inventory.json')
    recorded_unique = read('runs/data-audit-20261201/comma-unique-segments.json')
    if ({x['folder'] for x in records} != {x['folder'] for x in preparation['selected_segments']}
            or not preparation['all_segments'] or len(records) != recorded_unique['unique_route_segments']
            or len(inv_routes) != recorded_inventory['routes']):
        raise ValueError('Current archive inventory differs from historical full preparation')
    driver_manifest = read('runs/comma-full-20261202/data/manifest.json')
    driver_start = read('runs/depthpro2-uve-20261203/road-navdp/run-start-0.json')
    driver_summary = read('runs/depthpro2-uve-20261203/road-navdp/summary.json')
    read('runs/depthpro2-uve-20261203/road-navdp/validation-selection.json')
    if driver_start['data_manifest_sha256'] != hashes['runs/comma-full-20261202/data/manifest.json']:
        raise ValueError('Current road driver data binding differs')
    if driver_start['resumed_from'] is not None or 'no old optimizer or policy weights' not in driver_start['initialization']:
        raise ValueError('Unexpected road driver ancestry requires separate enumeration')
    driver_sets = {p: {x['route'] for x in driver_manifest['windows'] if x['split'] == p} for p in ('train', 'val')}
    driver = {p: {**scope(rs), 'windows': sum(x['split'] == p for x in driver_manifest['windows']),
                   'segments': sum(x['split'] == p for x in driver_manifest['segments'])}
              for p, rs in driver_sets.items()}
    driver.update({'initialization': driver_start['initialization'], 'resumed_from': None,
                   'ancestry_note': '当前RoadNavDP头从随机初始化训练；旧comma-pilot/full轨迹权重不是它的祖先。冻结DepthPro2外部预训练数据未在本清单穷尽。',
                   'validation_use': driver_summary['validation_note'], 'global_step': driver_summary['global_step'],
                   'coverage': driver_summary['coverage']})
    video_sets = defaultdict(set)
    manifest_records, sample_ids, selected_routes = [], defaultdict(set), set()
    for name in VIDEO_MANIFESTS:
        m = read(name)
        by_part = defaultdict(set)
        count = Counter()
        for row in m['samples']:
            p = partition(row)
            by_part[p].add(row['route'])
            video_sets[p].add(row['route'])
            sample_ids[p].add(row['sample_id'])
            count[p] += 1
        # Selection/rejection metadata is exposure, not proof of a gradient update.
        for key in ('route_selection', 'selected_segments', 'segments', 'rejected_segments', 'rejected_routes'):
            for row in m.get(key, []):
                if isinstance(row, dict) and row.get('route'):
                    selected_routes.add(row['route'])
                elif isinstance(row, str) and '|' in row:
                    selected_routes.add(row)
        manifest_records.append({'path': name, 'sha256': hashes[name], 'partitions': {
            p: {**scope(rs), 'windows': count[p]} for p, rs in sorted(by_part.items())}})
    reservation = read(OPT + 'data-reservation.json')
    recipe = read(OPT + 'sealed-final-recipe-deterministic.json')
    final = read(OPT + 'final-results.json')
    read(OPT + 'optimization-contract.json')
    final_audit = read(OPT + 'sealed-test-final/evaluation-deterministic/audit.json')
    read(OPT + 'sealed-test-final/evaluation-deterministic/results.json')
    if (final_audit['status'] != 'passed'
            or final['evaluation_audit_sha256'] != hashes[OPT + 'sealed-test-final/evaluation-deterministic/audit.json']
            or final['evaluation_results_sha256'] != hashes[OPT + 'sealed-test-final/evaluation-deterministic/results.json']):
        raise ValueError('Final independent evaluation record changed')
    launch = read('runs/miniworld-online-20261208/launch.json')
    selected_plan = read(OPT + 'residual-perceptual-pilot-perceptual4/experiment-plan.json')['config']
    ancestry = selected_plan['warm_start']['training_provenance']
    for name in ('deterministic-residual', 'prior-bridge-bridge', 'lora-original'):
        read(OPT + name + '/experiment-plan.json')
    read('runs/miniworld-motion-20261207/experiment-plan.json')
    if (candidate_identity(recipe['candidate']) != candidate_identity(final['candidate'])
            or candidate_identity(recipe['candidate']) != candidate_identity(launch['candidate'])):
        raise ValueError('Online, frozen recipe and final result candidate identities differ')
    if final['recipe']['sha256'] != hashes[OPT + 'sealed-final-recipe-deterministic.json']:
        raise ValueError('Final result recipe binding differs')
    video_exposed = set().union(selected_routes, *video_sets.values())
    video_days = {day(r) for r in video_exposed} | set(reservation['previously_seen_or_screened_days'])
    driver_exposed = driver_sets['train'] | driver_sets['val']
    union = driver_exposed | video_exposed
    union_days = {day(r) for r in union} | video_days
    remaining = common_unexposed(inv_routes, union, union_days)
    clips = literal(root / 'scripts/miniworld_online_source.py', 'CLIPS')
    clip_rows = []
    for name, c in clips.items():
        clip_rows.append({'clip': name, 'route': c['route'], 'recording_day': day(c['route']), 'folder': c['folder'],
                          'raw_video_exists': (Path(snapshot) / 'raw_data' / c['folder'] / 'video.hevc').is_file(),
                          'driver_partition': 'train' if c['route'] in driver_sets['train'] else 'val',
                          'video_partition': 'dev' if c['route'] in video_sets['dev'] else 'other_exposed',
                          'independent_for_both_branches': c['route'] in remaining['routes'],
                          'label': '演示回放；不是双分支独立测试'})
    proof = {'archive_routes_equal_driver_train_union_val': inv_routes == driver_exposed,
             'archive_folders_equal_full_preparation': True,
             'full_preparation_segments': len(preparation['selected_segments']),
             'actual_driver_segments': len(driver_manifest['segments']),
             'excluded_or_failed_driver_segments': len(records) - len(driver_manifest['segments']),
             'driver_train_val_routes_disjoint': driver_sets['train'].isdisjoint(driver_sets['val']),
             'driver_train_val_days_disjoint': {day(r) for r in driver_sets['train']}.isdisjoint({day(r) for r in driver_sets['val']})}
    now = datetime.now(timezone.utc).isoformat()
    data = {'schema': 'miniworld-online-data-independence-v1', 'created_utc': now,
            'status': 'complete_metadata_inventory', 'read_scope': 'JSON来源/分区字段、源码、ZIP目录、文件存在性；不解码视频，不加载模型，不读取NPZ或计算标签指标。',
            'inventory': {**scope(inv_routes), 'snapshot_revision': REVISION, 'segments': len(records),
                          'archives': archives, 'observation_members_present_segments': sum(x['observation_members_present'] for x in records),
                          'payload_integrity_rehashed': False, 'required_members_only_proves_presence_not_decodability': True},
            'driver': driver,
            'video': {'actual_exported_partitions_union': {p: {**scope(rs), 'unique_exported_window_ids': len(sample_ids[p])} for p, rs in sorted(video_sets.items())},
                      'manifest_inventory': manifest_records, 'selected_or_screened_routes': scope(selected_routes),
                      'selected_or_screened_days': sorted(video_days), 'previously_screened_day_provenance': reservation['previously_seen_or_screened_days'],
                      'candidate': recipe['candidate'], 'parent_and_ancestors': [ancestry['checkpoint'], *ancestry['ancestors']],
                      'candidate_training_days_including_ancestors': selected_plan['training_recording_days'],
                      'partition_note': '旧val按eval_partition区分dev/test；已出结果的历史test单列为评估曝光，不称其参与梯度。导出窗口数不等于训练逐步消费数。',
                      'external_pretraining': 'MiniWorld RE10K及DepthPro2预训练另有来源；这里不声称已排除一切外部预训练重叠。'},
            'exposure_union': {**scope(union), 'days': sorted(union_days), 'day_count': len(union_days),
                               'policy': '任一分支训练、选择、评估或筛查过的完整路线/日期均不能作为新的双分支独立测试。'},
            'common_unexposed': {**remaining, 'usable_source_candidates': [],
                                 'conclusion': '现有本地数据没有两分支共同未曝光的路线/日期；需要另取双方均未使用的完整录制日。'},
            'current_demo_clips': clip_rows, 'proof': proof, 'source_sha256': hashes.copy(),
            'limitations': ['仅对当前本地comma2k19快照给出完备路线集合证明，不代表所有公开或外部数据。',
                            '可用源目录检查不重新解码所有视频；零候选结论来自曝光覆盖，与源质量无关。',
                            '此前64窗可作为冻结视频候选的最终测试，不能提升为现有驾驶分支或整体系统的独立测试。']}
    data_bytes = (json.dumps(data, ensure_ascii=False, indent=2) + '\n').encode()
    urls = {x[0]: x[1] for x in LOOKUPS}
    claims = []
    def claim(i, text, public, ps, ls, local, limits):
        claims.append(dict(id=i, claim=text, public_source=[urls[x] for x in public], public_status=ps,
                           local_status=ls, local_evidence=local, limitations=limits))
    claim('tesla_architecture', '图解中的共享UVE、分支参数量和18/36 Hz等Tesla架构说法仍需原始材料核实。',
          ['tesla_shared_features_post', 'tesla_product_post', 'tesla_engineering_post', 'tesla_webcast'], '待核实', '本地仅保存引用图解',
          ['docs/FSD-V15-技术架构图解.html', 'docs/资料来源.md'], '原帖本次无法访问不等于未披露；本地实验不证明Tesla实现。')
    claim('shared_weights', '当前两分支使用同一Depth Pro 2权重对象，但分别编码不同尺寸/时序图像；尚未同一次特征同时喂两分支。',
          ['depthpro2'], '上游可核实；本地组合另见源码', '已接通推理；未联合训练',
          ['scripts/run_miniworld_online.py', 'scripts/miniworld_live_driver.py', 'runs/miniworld-online-20261208/launch.json'],
          '共享权重不等于共享特征；原驾驶头使用192×256独立单帧特征，视频使用256×448流式特征。')
    claim('video_model', '视频分支由MiniWorld RE10K权重加UVE适配器和LoRA训练，当前候选是确定性残差预测，生成未来8帧。',
          ['miniworld'], '上游块因果DiT与Rectified Flow可核实', '本地残差分支已训练并冻结到2304步',
          [OPT + 'sealed-final-recipe-deterministic.json', OPT + 'residual-perceptual-pilot-perceptual4/experiment-plan.json'],
          '本地最终算法不是原始多步流采样，也未实现Tesla条件均值流；输出原相机视角，不是任意鸟瞰照片。')
    claim('driver_model', '驾驶头输出3条候选轨迹，每条8个未来位置，并按模型分数选首选轨迹。',
          ['comma'], '数据来源可核实；本地模型非Tesla模型', 'RoadNavDP已训练27460步',
          ['scripts/miniworld_live_driver.py', 'runs/depthpro2-uve-20261203/road-navdp/summary.json'],
          '坐标原点是当前相机/设备，x向前、y向左；没有车辆控制闭环，不能据此宣称自动驾驶能力。')
    claim('raw_online', '输入从原HEVC依时间戳回放，在线重新计算视觉特征和两分支结果；不读取预计算生成结果。',
          ['comma'], '原数据视频/CAN来源可核实', '已有原始视频在线推理入口',
          ['scripts/miniworld_online_source.py', 'scripts/run_miniworld_online.py', 'runs/miniworld-online-20261208/launch.json'],
          '10 Hz输入回放时钟、实际推理耗时与预测所对应的未来时间应分别展示；在线回放不是实车摄像头采集。')
    claim('depth', 'Depth Pro 2被冻结，同时提供视觉特征和深度估计。', ['depthpro2'], '作者仓库可核实', '本地冻结FP32编码器',
          ['runs/miniworld-online-20261208/launch.json', 'scripts/depthpro2_streaming_uve.py'],
          '本地使用名义内参；当前道路演示没有独立激光深度真值核验，彩色深度图不是可靠距离测量证明。')
    claim('image_metrics', 'SSIM衡量图像结构相似性，通常越高越好；LPIPS衡量感知距离，越低越相似。',
          ['ssim', 'lpips'], '作者原始页面已核实', '仅用于配对图像质量评估',
          [OPT + 'optimization-contract.json'], '图像相似不等于运动正确、轨迹准确或驾驶安全；指标范围和实现固定才可比较。')
    claim('offline_gate', '冻结视频候选在64个最终测试窗口通过既定画质与生成解码耗时门槛。',
          [], '本地实验事实', '已有独立结果审计', [OPT + 'final-results.json', OPT + 'sealed-test-final/evaluation-deterministic/audit.json'],
          '门槛只覆盖声明的视频生成/解码范围，不含全部UVE、先验编码、驾驶与显示链路；不声称每条路线均改善。')
    claim('data_independence', '本地178条路线、89个录制日均已被驾驶训练或验证使用；现有双分支共同未曝光路线为0。',
          ['comma'], '数据作者可核实；划分是本地实验', '已按清单与原ZIP目录核对',
          ['runs/miniworld-verified-online-20261208/data-independence.json'],
          '白天/夜间片段是视频开发集、驾驶训练集；只能展示运行效果，不能称新独立泛化测试。')
    claim('tesla_scope', '本地工程是研究原型，尚未复现Tesla量产效果、数据规模、硬件时延或安全能力。',
          ['tesla_support'], '产品监督要求可核实；量产架构细节待核实', '仅原视频回放与离线实验',
          ['runs/miniworld-online-20261208/launch.json'], '不把结构相似、图像指标或单机速度等同于完整FSD复现。')
    node_specs = [('raw', '原HEVC + 过去CAN'), ('video_pre', '视频历史：4×256×448'),
                  ('driver_pre', '驾驶历史：4×192×256'), ('weights', '同一冻结Depth Pro 2权重'),
                  ('video_uve', '独立视频流式特征'), ('driver_uve', '独立驾驶单帧特征'),
                  ('video', 'MiniWorld + UVE/LoRA残差分支'), ('driver', 'RoadNavDP轨迹头'),
                  ('frames', '原相机未来8帧'), ('trajectory', '3×8×2候选轨迹'), ('depth', '深度估计')]
    edge_specs = [('raw', 'video_pre', '只用已观测帧'), ('raw', 'driver_pre', '0.5秒历史采样'),
                  ('video_pre', 'video_uve', '一次视频编码流程'), ('driver_pre', 'driver_uve', '另一次驾驶编码流程'),
                  ('weights', 'video_uve', '共用参数'), ('weights', 'driver_uve', '共用参数，不共用张量'),
                  ('video_uve', 'video', '条件特征'), ('driver_uve', 'driver', '原训练特征规格'),
                  ('video', 'frames', '确定性预测'), ('driver', 'trajectory', '候选与评分'), ('video_uve', 'depth', '同源深度头')]
    evidence = {'schema': 'miniworld-online-evidence-v1', 'created_utc': now, 'status': 'source_inventory_complete',
                'claims': claims, 'source_lookups': [dict(id=i, url=u, outcome=o, checked_date='2026-12-08',
                method='本会话web.open/find；脚本重跑不重新联网', note=n) for i, u, o, n in LOOKUPS],
                'graph': {'nodes': [dict(id=i, label=l, status='本地当前推理路径') for i, l in node_specs],
                          'edges': [dict(**{'from': a, 'to': b}, label=l) for a, b, l in edge_specs],
                          'scope': '同权重、分开编码、独立训练的两分支；没有共享同一次feature tensor或闭环控制。'},
                'candidate': recipe['candidate'], 'driver': launch['driver'], 'uve': launch['uve'],
                'prior_launch': {'path': 'runs/miniworld-online-20261208/launch.json', 'sha256': hashes['runs/miniworld-online-20261208/launch.json']},
                'new_run_inference_verified_by_this_inventory': False,
                'data_independence_file': 'data-independence.json', 'data_independence_sha256': hashlib.sha256(data_bytes).hexdigest(),
                'source_sha256': hashes, 'limitations': ['证据清单不替代新在线会话自身的逐次推理记录。', '本次未GPU推理、未读取视频像素、未重算任何质量指标。']}
    out.mkdir(parents=True, exist_ok=True)
    (out / 'data-independence.json').write_bytes(data_bytes)
    (out / 'evidence.json').write_text(json.dumps(evidence, ensure_ascii=False, indent=2) + '\n')
    return data, evidence


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--snapshot', type=Path)
    args = p.parse_args()
    data, evidence = build(snapshot=args.snapshot)
    print(json.dumps({'status': data['status'], 'routes': data['inventory']['route_count'],
                      'days': data['inventory']['day_count'], 'common_unexposed': data['common_unexposed']['route_count'],
                      'proof': data['proof'], 'claims': len(evidence['claims'])}, ensure_ascii=False))


if __name__ == '__main__':
    main()

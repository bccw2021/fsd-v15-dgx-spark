"""Last-step intervention. CPU scoring after each atomic forecast.

python3 -B -m V4.late_score --wait 3600
python3 -B -m V4.late_score --check
python3 -B -m V4.late_score --check --rescore
"""
from __future__ import annotations

import argparse
from pathlib import Path

from . import compare, score, vehicle
from .score import ARMS, RUN, ROOT, REFERENCE, read, require, sha, write

ALL = (*ARMS, 'late')
SCRIPT = Path(__file__).resolve()
PIN = {**compare.PINNED,
       ROOT/'V4/LATE.md':'55182c86b46ddc52416e50b8be77ebed25bc4f7df66b0e9c3da1e1b79f7456ad',
       ROOT/'V4/score.py':'ee63cb1c9f84fe1e68c23b7f7c27d7a890046259170e942fd71da8e826794541',
       ROOT/'V4/compare.py':'0438e33bf2f772fc71f38146940ad2b86f377a8e61dd000ef5b8def33237b323',
       ROOT/'V4/vehicle.py':'6278115aa35dcb30b0550b9cc8bfe1d5828d8cfc1f2a32faaa0b71982aca0d40',
       RUN/'v4-47.json':'fc6503fc80ce7cf7b57e5ad41d3113fadff972b4a351cd96e55717f9de582809',
       RUN/'verdict.json':'e91d0249861231cc06c8359040a726b29efdeee157f9001a414b481b92e606ad',
       RUN/'driving.json':'b2d5ebc9a6c1247f8c2833c77b035243b5d2ed73a6e28260d06baca630bcb301'}


def evaluate(wait, check):
    # Extend only the accepted CLI arm for this process. Keep the original
    # scorer and its output protocol byte-for-byte unchanged.
    original = score.ARMS
    try:
        score.ARMS = ALL
        packet = score.evaluate('late', wait)
    finally:
        score.ARMS = original
    packet['sources'][str(SCRIPT.relative_to(ROOT))] = sha(SCRIPT)
    write(RUN/'late/score47.json', packet, check)


def injection(rows, manifests):
    old, new = [manifests[n]['code'] for n in ('v4','late')]
    require(all(new.get(k) == h for k,h in old.items())
            and {'V4/late.py','V4/late_schedule.py','V4/LATE.md'} <= new.keys(),
            'last-step arm must retain the V4 sources and trained weights')
    for row in rows:
        name, n = row['key'], row['steps']
        v, late = [row['controls'][arm] for arm in ('v4','late')]
        a, b = [read(RUN/arm/name/'result.json')['trace']['control'] for arm in ('v4','late')]
        require(n in (2,4) and b['active_by_step'] == [False]*(n-1)+[True] and b['cache_steps']==[n-1,1]
                and all(type(x) is bool for x in b['active_by_step']),
                name + ' invalid last step schedule')
        require(a['delta_sha'] == b['delta_sha'] and
                all(late[k] == v[k] for k in ('native_sha256','visual_sha256','geometry_sha256',
                                              'gate_file_sha','changed','rms','maximum')),
                name + ' condition changed beyond timing')
        late.update(active_by_step=b['active_by_step'], cache_steps=b['cache_steps'],
                    delta_sha=b['delta_sha'])
    require(sum(w['steps']==4 for w in rows)==7, 'sampler support changed')


def cohorts(rows, packs, ids):
    result = {}
    for name, previous in read(RUN/'verdict.json')['groups'].items():
        keys = packs['anchor']['groups'][name]['keys']
        subset = [r for r in rows if r['key'] in keys]
        g = packs['late']['groups'][name]
        require(keys == g['keys'], 'changed subgroup ' + name)
        previous['joint_angles'] = compare.angles(subset, ALL)
        previous['by_arm']['late'] = dict(
            images=g['images'], latency_s=g['latency_s'], angle_windows=g['angle']['valid_windows'],
            late_outside_mae=g['late_outside']['mae'], vehicles_late=ids['groups'][name]['late']['pooled'],
            vehicles_end=g['end']['matched'], strict_end=g['end']['strict'])
        result[name] = previous
    return result


def report(check):
    base = read(REFERENCE/'metrics.json')
    packs, indices = {}, {}
    for arm in ALL:
        packs[arm], indices[arm] = compare.inputs(arm, base)
    rows = compare.recompute(base, packs, indices)
    injection(rows, indices)
    ids = vehicle.audit(packs['late'])
    write(RUN/'identity/late.json', ids, check)
    pairs = {a:compare.compare(packs, rows, a, 'late') for a in ARMS}
    tests = {'vs_'+a:compare.checks(pairs[a]) for a in ARMS}
    groups = cohorts(rows,packs,ids)
    g = groups['large_right']['by_arm']['late']
    hits = g['vehicles_late']
    tests['absolute'] = dict(
        original_lpips=pairs['anchor']['groups']['original']['by_metric']['lpips']['delta'] < 0,
        end=g['vehicles_end'] >= 7, strict_end=g['strict_end'] >= 5,
        late=hits['matched_boxes'] >= 30, continuity=hits['continuous_pairs'] >= 19)
    # The all-steps arm is an extra diagnostic, not a change to the locked targets.
    failed = [a+'/'+k for a,t in tests.items() if a != 'vs_v4' for k,ok in t.items() if not ok]
    old = read(RUN/'verdict.json')
    files = [SCRIPT,*PIN,RUN/'late-47.json',RUN/'identity/late.json',
             *(RUN/a/'score47.json' for a in ALL)]
    result = dict(arm='late', plan_sha256=old['plan_sha256'], checks=tests, failed=failed,
        performance_pass=not failed, controls={r['key']:r['controls'] for r in rows},
        latent_changes={a:sum(r['controls']['late']['latent_sha256'] != r['controls'][a]['latent_sha256']
                              for r in rows) for a in ('zero','v4')},
        legacy={**old['legacy'],'late':vehicle.legacy(packs['late'],ids)},
        driver_matches_V3={**old['driver_matches_V3'],'late':len(rows)},
        groups=groups, comparisons=pairs, sha256={str(f.relative_to(ROOT)):sha(f) for f in files},
        notes='Post-hoc intervention on V4. Uses the locked V4 targets without changing the original verdict. '
              'vs_v4 is diagnostic only. Four-way intersection for joint angles. '
              'Pairwise angles use pair-specific valid windows. No new independent test trips.')
    write(RUN/'late-compare.json',result,check)
    print('matched late', hits['matched_boxes'], '/60 paired', hits['continuous_pairs'],
          '/37 end', g['vehicles_end'], '/14 strict',g['strict_end'], '/14')
    print('failed',failed,'relative to all steps',tests['vs_v4'])
    print('legacy',result['legacy']['late']['count_passed'],'/27 unchanged',
          result['legacy']['late']['unchanged_of_40'],'/40')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--wait',type=int,default=0)
    cli.add_argument('--check',action='store_true',help='Verify frozen inputs and recompute comparisons')
    cli.add_argument('--rescore',action='store_true',help='Re-run LPIPS, optical tracking and object detector too')
    args = cli.parse_args()
    for p,h in PIN.items():
        require(sha(p) == h, 'changed V4 dependency ' + str(p))
    if not args.check or args.rescore:
        evaluate(args.wait,args.check)
    report(args.check)

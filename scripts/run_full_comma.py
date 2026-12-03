"""Durable local pipeline: all-cache preparation, continuation training, report.

Run in a dedicated container. It exits on a failed stage and records that failure.
Use --resume to reuse verified prepared segments and the latest training checkpoint.
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import subprocess
import sys


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--run',type=Path,required=True)
    cli.add_argument('--snapshot',type=Path,required=True)
    cli.add_argument('--prior-run',type=Path,required=True)
    cli.add_argument('--resume',action='store_true')
    args=cli.parse_args()
    args.run.mkdir(parents=True,exist_ok=True)
    status_path=args.run/'pipeline-status.json'
    if status_path.exists() and not args.resume:
        raise FileExistsError('Existing pipeline; use --resume explicitly')
    child=None
    def terminate(signum,frame):
        if child is not None: child.send_signal(signum)
        raise SystemExit(128+signum)
    signal.signal(signal.SIGTERM,terminate)
    signal.signal(signal.SIGINT,terminate)
    prep=[sys.executable,'-u','scripts/prepare_comma_pilot.py','--snapshot',str(args.snapshot),
          '--output',str(args.run/'data'),'--all-segments','--seed','17','--device','cuda',
          '--reuse-data',str(args.prior_run/'data')]
    if args.resume and (args.run/'data/preparation.json').exists():prep+=['--resume']
    train=[sys.executable,'-u','scripts/train_comma_pilot.py','--data',str(args.run/'data'),
           '--output',str(args.run/'training'),'--epochs','100','--batch-size','64','--lr','0.0001',
           '--seed','17','--device','cuda','--patience','15','--min-epochs','20','--min-delta','0.005',
           '--prior-data',str(args.prior_run/'data')]
    if args.resume and (args.run/'training/last.pt').exists():train+=['--resume']
    else:train+=['--continue-from',str(args.prior_run/'training/best.pt')]
    report=[sys.executable,'scripts/report_comma_pilot.py','--run',str(args.run)]
    record={'started_utc':datetime.now(timezone.utc).isoformat(),'pid':os.getpid(),
            'all_cached_segments':True,'stages':[],'resume':args.resume}
    def save():
        tmp=status_path.with_suffix('.tmp')
        tmp.write_text(json.dumps(record,indent=2)+'\n');os.replace(tmp,status_path)
    try:
        for name,command in [('prepare',prep),('train',train),('report',report)]:
            record['status']='running';record['stage']=name
            entry={'stage':name,'command':command,'started_utc':datetime.now(timezone.utc).isoformat()}
            record['stages'].append(entry);save()
            if name=='prepare' and args.resume and (args.run/'data/manifest.json').is_file():
                completed=json.loads((args.run/'data/manifest.json').read_text())
                if not completed['contract'].get('all_segments') or Path(completed['snapshot']).name!=args.snapshot.name:
                    raise ValueError('Completed data does not match full-data request')
                entry.update({'exit_code':0,'skipped':'completed manifest preserved for training resume'})
                save();continue
            print(json.dumps({'stage':name,'command':command}),flush=True)
            with (args.run/f'{name}.log').open('a' if args.resume else 'w') as log:
                child=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT)
                code=child.wait()
            entry.update({'exit_code':code,'finished_utc':datetime.now(timezone.utc).isoformat()})
            if code:raise RuntimeError(f'{name} exited {code}; see {args.run/name}.log')
            save()
        record['status']='completed';record['finished_utc']=datetime.now(timezone.utc).isoformat();save()
    except BaseException as error:
        record['status']='failed';record['error']=str(error);save()
        raise


if __name__=='__main__':main()

import argparse
from datetime import datetime,timezone
import importlib.metadata
import platform
from pathlib import Path
import subprocess
import time
from .config import Config
from .experiments import run_main_experiment,run_fairness_sweep
from .reporting import write_json,analyze
from .plotting import plot

def main() -> None:
    parser=argparse.ArgumentParser(description='Исследовательский симулятор fairness pricing')
    sub=parser.add_subparsers(dest='command',required=True)
    run=sub.add_parser('run'); run.add_argument('--config',required=True); run.add_argument('--out',required=True)
    run.add_argument('--experiment',choices=['main','sweep','all'],default='all'); run.add_argument('--seed',type=int)
    for name in ('analyze','plot'): sub.add_parser(name).add_argument('--input',required=True)
    args=parser.parse_args()
    if args.command!='run':
        (analyze if args.command=='analyze' else plot)(Path(args.input)); return
    c=Config.load(args.config)
    if args.seed is not None: c=Config(**{**c.dict(),'seed':args.seed})
    out=Path(args.out)
    if out.exists() and any(out.iterdir()): parser.error('Выходной каталог непуст: выберите новый --out')
    for p in (out,out/'data',out/'report',out/'figures'): p.mkdir(parents=True,exist_ok=True)
    write_json(out/'config_resolved.json',c.dict())
    try:
        git=subprocess.run(['git','rev-parse','HEAD'],capture_output=True,text=True,check=False)
        dirty=subprocess.run(['git','status','--porcelain'],capture_output=True,text=True,check=False)
        commit=git.stdout.strip() if git.returncode==0 else None
        is_dirty=bool(dirty.stdout.strip()) if dirty.returncode==0 else None
    except FileNotFoundError:
        commit=None; is_dirty=None
    manifest=dict(profile=c.profile,status='partial',requested_experiment=args.experiment,completed_experiments=[],master_seed=c.seed,
                  seed_scheme='SeedSequence(master_seed, spawn_key=(experiment,replicate,delta_index,purpose[,strategy])); experiment 0=main/1=sweep; purpose 0=calibration,1=test,2=train_environment,3=exploration; strategy 1=q_learning/2=penalty/3=shield',
                  versions={'python':platform.python_version(),**{k:importlib.metadata.version(k) for k in ('numpy','pandas','scipy','matplotlib','pytest')}},
                  started_at=datetime.now(timezone.utc).isoformat(),parameters=c.dict(),git_commit=commit,git_dirty=is_dirty)
    write_json(out/'manifest.json',manifest); start=time.monotonic()
    try:
        for name,fn in [('main',run_main_experiment),('sweep',run_fairness_sweep)]:
            if args.experiment in ('all',name):
                fn(c,out); manifest['completed_experiments'].append(name); write_json(out/'manifest.json',manifest)
        analyze(out); plot(out); manifest['status']='complete'
    except KeyboardInterrupt:
        manifest['status']='partial'; manifest['error']='Interrupted'; raise
    except Exception as exc:
        manifest['status']='failed'; manifest['error']=repr(exc); raise
    finally:
        manifest['elapsed_seconds']=time.monotonic()-start; manifest['ended_at']=datetime.now(timezone.utc).isoformat(); write_json(out/'manifest.json',manifest)

if __name__=='__main__': main()

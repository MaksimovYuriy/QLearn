"""Раздельные потоки: (experiment, replicate, delta_index, purpose, strategy)."""
from pathlib import Path
import pandas as pd
from .config import Config
from .actions import ActionSpace
from .agents import FixedAgent,QAgent
from .scenarios import generate_scenarios,stream
from .training import train
from .evaluation import evaluate

STRATEGIES=('fixed','q_learning','penalty','shield')

def run_main_experiment(c: Config, out: Path) -> None:
    actions=ActionSpace(c); calibration=[]; episodes=[]; histories=[]; trajectories=[]
    for rep in range(c.main_replicates):
        print(f'A: повторение {rep+1}/{c.main_replicates}',flush=True)
        scenarios=generate_scenarios(c,stream(c,0,rep,0,0),c.calibration_episodes)
        scores=[]
        for price in actions.prices:
            rows,_=evaluate(FixedAgent(actions,int(price)),c,actions,scenarios,c.delta)
            scores.append(sum(r['margin'] for r in rows)/len(rows))
        selected=int(actions.prices[scores.index(max(scores))])
        calibration.extend(dict(replicate_id=rep,price=int(p),mean_margin=s,calibration_episodes=len(scenarios),selected=int(p==selected)) for p,s in zip(actions.prices,scores))
        test=generate_scenarios(c,stream(c,0,rep,0,1),c.eval_episodes)
        for si,strategy in enumerate(STRATEGIES):
            meta=dict(strategy=strategy,delta=c.delta,**{'lambda':c.penalty if strategy=='penalty' else 0},replicate_id=rep)
            if strategy=='fixed': agent=FixedAgent(actions,selected)
            else:
                agent=QAgent(c,actions,strategy,c.delta)
                history=train(agent,stream(c,0,rep,0,2,si),stream(c,0,rep,0,3,si))
                if strategy=='shield' and any(r['violation_count'] for r in history): raise RuntimeError('training shield violation')
                histories.extend(dict(experiment='main',**meta,**r) for r in history)
            rows,traj=evaluate(agent,c,actions,test,c.delta)
            episodes.extend(dict(**meta,seed_id=f'{c.seed}:0:{rep}:0:1',**r) for r in rows)
            if rep==0: trajectories.extend(dict(strategy=strategy,replicate_id=0,scenario_id=0,**r) for r in traj)
        # Save completed repetitions so interruption does not discard all observations.
        pd.DataFrame(episodes).to_csv(out/'data/main_episodes.csv',index=False)
        pd.DataFrame(calibration).to_csv(out/'data/calibration.csv',index=False)
        pd.DataFrame(trajectories).to_csv(out/'data/example_trajectory.csv',index=False)
        pd.DataFrame(histories).to_csv(out/'data/main_training.csv',index=False)

def run_fairness_sweep(c: Config,out: Path) -> None:
    actions=ActionSpace(c); episodes=[]; histories=[]
    for di,delta in enumerate(c.deltas):
        for rep in range(c.sweep_replicates):
            print(f'B: Δ={delta}, повторение {rep+1}/{c.sweep_replicates}',flush=True)
            agent=QAgent(c,actions,'shield',delta)
            history=train(agent,stream(c,1,rep,di,2),stream(c,1,rep,di,3))
            if any(r['violation_count'] for r in history): raise RuntimeError('training shield violation')
            meta=dict(strategy='shield',delta=delta,**{'lambda':0},replicate_id=rep)
            histories.extend(dict(experiment='sweep',**meta,**r) for r in history)
            test=generate_scenarios(c,stream(c,1,rep,di,1),c.eval_episodes)
            rows,_=evaluate(agent,c,actions,test,delta)
            if any(r['violation_count'] for r in rows): raise RuntimeError('evaluation shield violation')
            episodes.extend(dict(**meta,seed_id=f'{c.seed}:1:{rep}:{di}:1',**r) for r in rows)
            pd.DataFrame(episodes).to_csv(out/'data/sweep_episodes.csv',index=False)
            pd.DataFrame(histories).to_csv(out/'data/sweep_training.csv',index=False)

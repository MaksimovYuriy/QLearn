from dataclasses import asdict
import numpy as np
from .config import Config
from .actions import ActionSpace
from .agents import QAgent,FixedAgent
from .scenarios import Scenario
from .environment import Environment
from .metrics import compute_episode_metrics

def evaluate(agent: QAgent|FixedAgent,c: Config,actions: ActionSpace,scenarios: list[Scenario],delta: int) -> tuple[list[dict],list[dict]]:
    env=Environment(c); rows=[]; trajectory=[]
    rng=np.random.default_rng(0) # no random policy decisions at epsilon=0; scenarios determine all sales
    for sid,scenario in enumerate(scenarios):
        state=env.reset(rng,scenario); steps=[]
        while not env.done:
            action=agent.select_action(state,0.,rng,deterministic_ties=True); step=env.step(actions.pairs[action]); steps.append(step); state=step.state
        rows.append(dict(scenario_id=sid,**compute_episode_metrics(steps,c,delta,c.penalty if agent.strategy=='penalty' else 0)))
        if sid==0:
            for s in steps:
                d=asdict(s); d.pop('state'); d.pop('done'); gap=abs(s.price_a-s.price_b)
                trajectory.append(dict(**d,price_gap=gap,excess=max(0,gap-delta),violation=int(gap>delta)))
    return rows,trajectory

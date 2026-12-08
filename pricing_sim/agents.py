import numpy as np
from .config import Config
from .actions import ActionSpace
from .environment import State

class FixedAgent:
    strategy='fixed'
    def __init__(self,actions: ActionSpace,price: int): self.action=actions.index((price,price))
    def select_action(self,state: State,epsilon: float,rng: np.random.Generator, deterministic_ties: bool=False) -> int: return self.action

class QAgent:
    def __init__(self,c: Config,actions: ActionSpace,strategy: str,delta: int):
        if strategy not in ('q_learning','penalty','shield'): raise ValueError(strategy)
        self.c=c; self.actions=actions; self.strategy=strategy; self.delta=delta
        self.allowed=actions.safe(delta) if strategy=='shield' else np.arange(len(actions.pairs))
        if not len(self.allowed): raise ValueError('empty mask')
        self.q=np.zeros((c.horizon,(c.stock+c.stock_bin-1)//c.stock_bin+1,len(actions.pairs)))
    def encode(self,state: State) -> tuple[int,int]: return state.day,(state.stock+self.c.stock_bin-1)//self.c.stock_bin
    def select_action(self,state: State,epsilon: float,rng: np.random.Generator, deterministic_ties: bool=False) -> int:
        if epsilon>0 and rng.random()<epsilon: a=int(self.allowed[rng.integers(len(self.allowed))])
        else:
            values=self.q[self.encode(state)][self.allowed]
            best=self.allowed[np.flatnonzero(values==values.max())]
            a=int(best[0]) if deterministic_ties else int(best[rng.integers(len(best))])
        if self.strategy=='shield' and self.actions.gaps[a]>self.delta: raise RuntimeError('shield action violation')
        return a
    def reward(self,margin: float,gap: int) -> float:
        penalty=self.c.penalty*max(0,gap-self.delta) if self.strategy=='penalty' else 0
        return (margin-penalty)/self.c.reward_scale
    def update(self,state: State,action: int,reward: float,next_state: State,done: bool) -> None:
        z=self.encode(state)
        future=0. if done else float(self.q[self.encode(next_state)][self.allowed].max())
        self.q[z][action]+=self.c.alpha*(reward+self.c.gamma*future-self.q[z][action])

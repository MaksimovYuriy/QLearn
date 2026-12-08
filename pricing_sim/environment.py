from dataclasses import dataclass
import numpy as np
from .config import Config
from .scenarios import Scenario

@dataclass(frozen=True)
class State:
    day: int
    stock: int

@dataclass(frozen=True)
class StepResult:
    state: State
    done: bool
    day: int
    stock_before: int
    price_a: int
    price_b: int
    demand_a: int
    demand_b: int
    sold_a: int
    sold_b: int
    stock_after: int
    revenue: int
    margin: int
    visitors_a: int
    visitors_b: int

def probability(price: float, u: float, v: float) -> float:
    return min(1.,max(0.,u-v*price))

def economics(pa: int,pb: int,qa: int,qb: int,cost: int) -> tuple[int,int]:
    return pa*qa+pb*qb,(pa-cost)*qa+(pb-cost)*qb

class Environment:
    def __init__(self,c: Config): self.c=c; self.done=True
    def reset(self,rng: np.random.Generator,scenario: Scenario|None=None) -> State:
        self.rng=rng; self.scenario=scenario; self.state=State(0,self.c.stock); self.done=False
        return self.state
    def step(self,action: tuple[int,int]) -> StepResult:
        if self.done: raise RuntimeError('step after terminal state')
        c=self.c; t,i=self.state.day,self.state.stock
        pa,pb=map(int,action)
        if any(p<c.price_min or p>c.price_max or (p-c.price_min)%c.price_step for p in (pa,pb)): raise ValueError('action outside grid')
        ta=probability(pa,c.u_a,c.v_a); tb=probability(pb,c.u_b,c.v_b)
        if self.scenario is None:
            da=int(self.rng.binomial(c.visitors_a,ta)); db=int(self.rng.binomial(c.visitors_b,tb))
            qa=da if da+db<=i else int(self.rng.hypergeometric(da,db,i))
            qb=db if da+db<=i else i-qa
        else:
            wants=self.scenario.purchase[t]<np.r_[np.full(c.visitors_a,ta),np.full(c.visitors_b,tb)]
            ids=np.flatnonzero(wants); da=int(wants[:c.visitors_a].sum()); db=int(wants[c.visitors_a:].sum())
            if len(ids)>i: ids=ids[np.argsort(self.scenario.priority[t,ids],kind='stable')[:i]]
            qa=int((ids<c.visitors_a).sum()); qb=len(ids)-qa
        remaining=i-qa-qb
        self.state=State(t+1,remaining); self.done=remaining==0 or t+1==c.horizon
        revenue,margin=economics(pa,pb,qa,qb,c.cost)
        return StepResult(self.state,self.done,t,i,pa,pb,da,db,qa,qb,remaining,revenue,margin,c.visitors_a,c.visitors_b)

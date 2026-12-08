import numpy as np
from .config import Config
from .environment import StepResult

def ratio(a: float,b: float) -> float: return a/b if b else float('nan')
def price_of_fairness(reference: float,fair: float) -> float: return 100*(reference-fair)/reference if reference>0 else float('nan')

def compute_episode_metrics(steps: list[StepResult],c: Config,delta: int,penalty: float=0) -> dict:
    n=len(steps); qa=sum(s.sold_a for s in steps); qb=sum(s.sold_b for s in steps)
    gaps=np.array([abs(s.price_a-s.price_b) for s in steps]); excess=np.maximum(0,gaps-delta)
    margin=sum(s.margin for s in steps)
    paid_a=ratio(sum(s.price_a*s.sold_a for s in steps),qa); paid_b=ratio(sum(s.price_b*s.sold_b for s in steps),qb)
    ca=ratio(qa,c.visitors_a*n); cb=ratio(qb,c.visitors_b*n)
    return dict(revenue=sum(s.revenue for s in steps),margin=margin,penalized_margin=margin-penalty*excess.sum(),units_sold_a=qa,units_sold_b=qb,remaining_stock=c.stock-qa-qb,active_days=n,mean_price_gap=ratio(gaps.sum(),n),max_price_gap=float(gaps.max()) if n else np.nan,violation_count=int((gaps>delta).sum()),violation_rate=ratio((gaps>delta).sum(),n),mean_excess=ratio(excess.sum(),n),offered_price_a=ratio(sum(s.price_a for s in steps),n),offered_price_b=ratio(sum(s.price_b for s in steps),n),paid_price_a=paid_a,paid_price_b=paid_b,paid_price_gap=abs(paid_a-paid_b),conversion_a=ca,conversion_b=cb,conversion_gap=abs(ca-cb),sell_through=ratio(qa+qb,c.stock))

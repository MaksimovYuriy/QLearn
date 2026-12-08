from dataclasses import dataclass, asdict, field
import json
import math
from pathlib import Path

@dataclass
class Config:
    profile: str = 'full'
    horizon: int = 30
    stock: int = 500
    cost: int = 300
    price_min: int = 500
    price_max: int = 1500
    price_step: int = 100
    visitors_a: int = 25
    visitors_b: int = 20
    u_a: float = 1.15
    u_b: float = 1.05
    v_a: float = .001
    v_b: float = .00055
    delta: int = 100
    penalty: float = 20
    stock_bin: int = 25
    train_episodes: int = 20000
    eval_episodes: int = 200
    calibration_episodes: int = 256
    main_replicates: int = 8
    sweep_replicates: int = 6
    deltas: list[int] = field(default_factory=lambda: [0,100,200,300,400,600,1000])
    alpha: float = .15
    gamma: float = 1.
    epsilon_start: float = 1.
    epsilon_end: float = .05
    decay_fraction: float = .8
    reward_scale: float = 1000.
    significance: float = .05
    seed: int = 42

    def __post_init__(self):
        for k in ('horizon','stock','price_step','visitors_a','visitors_b','stock_bin','train_episodes','eval_episodes','calibration_episodes','main_replicates','sweep_replicates'):
            v = getattr(self,k)
            if type(v) is not int or v <= 0: raise ValueError(k)
        for k in ('cost','price_min','price_max','delta','seed'):
            if type(getattr(self,k)) is not int or getattr(self,k)<0: raise ValueError(k)
        if self.price_max<self.price_min or (self.price_max-self.price_min)%self.price_step: raise ValueError('price grid')
        if not self.deltas or any(type(d) is not int or d<0 for d in self.deltas): raise ValueError('deltas')
        for k in ('u_a','u_b','v_a','v_b','penalty','alpha','gamma','epsilon_start','epsilon_end','decay_fraction','reward_scale','significance'):
            if not math.isfinite(getattr(self,k)): raise ValueError(k)
        if min(self.v_a,self.v_b,self.penalty)<0 or self.reward_scale<=0: raise ValueError('scale/sensitivity')
        if not (0<self.alpha<=1 and 0<=self.gamma<=1 and 0<=self.epsilon_end<=self.epsilon_start<=1 and 0<self.decay_fraction<=1 and 0<self.significance<1): raise ValueError('hyperparameters')

    @classmethod
    def load(cls, path: str|Path) -> "Config": return cls(**json.loads(Path(path).read_text(encoding='utf-8')))
    def dict(self) -> dict: return asdict(self)

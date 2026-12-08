from itertools import product
import numpy as np
from .config import Config

class ActionSpace:
    def __init__(self, c: Config):
        self.prices = np.arange(c.price_min,c.price_max+1,c.price_step)
        self.pairs = np.array(list(product(self.prices, repeat=2)), dtype=int)
        self.gaps = np.abs(self.pairs[:,0]-self.pairs[:,1])
    def index(self, pair: tuple[int,int]) -> int:
        hits=np.flatnonzero(np.all(self.pairs==pair,axis=1))
        if not len(hits): raise ValueError('Price outside grid')
        return int(hits[0])
    def safe(self, delta: int) -> np.ndarray: return np.flatnonzero(self.gaps<=delta)

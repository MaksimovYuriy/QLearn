from dataclasses import dataclass
import numpy as np
from .config import Config

@dataclass(frozen=True)
class Scenario:
    purchase: np.ndarray
    priority: np.ndarray

def generate_scenarios(c: Config, rng: np.random.Generator, count: int) -> list[Scenario]:
    shape=(c.horizon,c.visitors_a+c.visitors_b)
    return [Scenario(rng.random(shape),rng.random(shape)) for _ in range(count)]

def stream(c: Config, *path: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence(c.seed,spawn_key=tuple(path)))

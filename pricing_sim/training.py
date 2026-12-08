from .config import Config
from .agents import QAgent
from .environment import Environment
import numpy as np

def epsilon(c: Config,episode: int) -> float:
    return max(c.epsilon_end,c.epsilon_start-(c.epsilon_start-c.epsilon_end)*episode/max(1,c.decay_fraction*(c.train_episodes-1)))

def train(agent: QAgent,env_rng: np.random.Generator,action_rng: np.random.Generator) -> list[dict]:
    c=agent.c; env=Environment(c); history=[]; block=[]
    for e in range(c.train_episodes):
        state=env.reset(env_rng); margin=0.; penalized=0.; violations=0; days=0; eps=epsilon(c,e)
        while not env.done:
            a=agent.select_action(state,eps,action_rng); result=env.step(agent.actions.pairs[a]); gap=int(agent.actions.gaps[a])
            reward=agent.reward(result.margin,gap)
            agent.update(state,a,reward,result.state,result.done)
            state=result.state; margin+=result.margin; penalized+=reward*c.reward_scale; violations+=gap>agent.delta; days+=1
        block.append((eps,margin,penalized,violations,days))
        if len(block)==100 or e==c.train_episodes-1:
            b=np.array(block)
            history.append(dict(episode_start=e-len(block)+1,episode_end=e,count=len(block),epsilon=b[:,0].mean(),margin=b[:,1].mean(),penalized_margin=b[:,2].mean(),violation_count=int(b[:,3].sum()),active_days=int(b[:,4].sum())))
            block=[]
    return history

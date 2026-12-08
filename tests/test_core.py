from dataclasses import replace
import numpy as np
import pytest
from scipy import stats
from pricing_sim.config import Config
from pricing_sim.actions import ActionSpace
from pricing_sim.environment import Environment, State, probability,economics
from pricing_sim.scenarios import Scenario,generate_scenarios,stream
from pricing_sim.agents import QAgent,FixedAgent
from pricing_sim.training import train,epsilon
from pricing_sim.evaluation import evaluate
from pricing_sim.metrics import compute_episode_metrics,price_of_fairness
from pricing_sim.statistics import analyze_correlation,aggregate_metrics
import pandas as pd

@pytest.mark.parametrize('u,v',[(1.15,.001),(1.05,.00055),(2,0),(0,1)])
def test_probability(u,v):
    p=[probability(x,u,v) for x in range(-1000,4000,10)]
    assert all(0<=a<=1 for a in p)
    assert all(a>=b for a,b in zip(p,p[1:]))

def test_control_values():
    assert probability(900,1.15,.001)==pytest.approx(.25)
    assert probability(900,1.05,.00055)==pytest.approx(.555)
    assert economics(800,900,3,2,300)==(4200,2700)

@pytest.mark.parametrize('delta,count',[(0,11),(100,31),(1000,121),(2000,121)])
def test_actions(delta,count):
    actions=ActionSpace(Config()); assert len(actions.pairs)==121
    assert len(actions.safe(delta))==count
    for i,pair in enumerate(actions.pairs): assert actions.index(pair)==i
    assert actions.index((500,600)) in actions.safe(100)

@pytest.mark.parametrize('stock',[1,5,500])
def test_environment(stock):
    c=Config(stock=stock,horizon=3); env=Environment(c); rng=stream(c,9)
    assert env.reset(rng)==State(0,stock)
    sold=0
    while not env.done:
        before=env.state; s=env.step((500,500))
        assert 0<=s.sold_a<=s.demand_a and 0<=s.sold_b<=s.demand_b
        assert isinstance(s.sold_a,int) and isinstance(s.sold_b,int)
        assert s.stock_after==before.stock-s.sold_a-s.sold_b>=0
        assert s.state.day==before.day+1
        if s.demand_a+s.demand_b<=before.stock: assert (s.sold_a,s.sold_b)==(s.demand_a,s.demand_b)
        else: assert s.sold_a+s.sold_b==before.stock
        sold+=s.sold_a+s.sold_b
    assert sold<=stock and (env.state.day==3 or env.state.stock==0)
    with pytest.raises(RuntimeError): env.step((500,500))
    assert env.reset(rng)==State(0,stock)


def test_scenario_reproducibility():
    c=Config(stock=4); scenario=generate_scenarios(c,stream(c,3),1)[0]
    results=[]
    for seed in [11,33]:
        env=Environment(c); env.reset(np.random.default_rng(seed),scenario); results.append(env.step((500,600)))
    assert results[0]==results[1]


def test_neutral_allocation():
    c=Config(stock=5,horizon=1,u_a=1,u_b=1,v_a=0,v_b=0,visitors_a=5,visitors_b=5)
    env=Environment(c); rng=stream(c,22); totals=[]
    for _ in range(3000): env.reset(rng); totals.append(env.step((500,500)).sold_a)
    assert np.mean(totals)==pytest.approx(2.5,abs=.06)


def test_update_and_mask():
    c=Config(horizon=3,alpha=.5); actions=ActionSpace(c); agent=QAgent(c,actions,'shield',100)
    s=State(0,500); nxt=State(1,490); agent.q[agent.encode(nxt)]=-10
    bad=int(np.flatnonzero(actions.gaps>100)[0]); agent.q[agent.encode(nxt)][bad]=100000
    agent.update(s,0,2,nxt,False); assert agent.q[agent.encode(s)][0]==-4
    agent.update(s,0,2,State(3,0),True); assert agent.q[agent.encode(s)][0]==-1
    agent.q[agent.encode(s)][bad]=1e10
    rng=stream(c,5)
    for eps in [0,.5,1]:
        for _ in range(200): assert actions.gaps[agent.select_action(s,eps,rng)]<=100


def test_reward_and_equivalence():
    c=Config(train_episodes=5,penalty=0); actions=ActionSpace(c)
    agents=[QAgent(c,actions,k,100) for k in ['q_learning','penalty']]
    histories=[train(a,stream(c,4),stream(c,5)) for a in agents]
    assert histories[0]==histories[1]; np.testing.assert_array_equal(agents[0].q,agents[1].q)
    p=QAgent(replace(c,penalty=20),actions,'penalty',100)
    assert p.reward(2700,100)==2.7
    assert p.reward(2700,200)==.7


def test_evaluate_frozen():
    c=Config(horizon=3,train_episodes=3); actions=ActionSpace(c); agent=QAgent(c,actions,'shield',0)
    train(agent,stream(c,2),stream(c,3)); before=agent.q.copy()
    scenarios=generate_scenarios(c,stream(c,1),2)
    rows,traj=evaluate(agent,c,actions,scenarios,0)
    np.testing.assert_array_equal(before,agent.q)
    assert all(r['violation_count']==0 and r['mean_price_gap']==0 for r in rows)
    assert rows==evaluate(agent,c,actions,scenarios,0)[0]
    assert all(r['stock_after']>=0 for r in traj)


def test_metrics():
    c=Config(horizon=1,stock=50,visitors_a=3,visitors_b=2)
    env=Environment(c); env.reset(stream(c,4),Scenario(np.zeros((1,5)),np.zeros((1,5))))
    step=env.step((800,900)); m=compute_episode_metrics([step],c,0,20)
    assert m['revenue']==4200 and m['margin']==2700 and m['penalized_margin']==700
    assert m['paid_price_gap']==100 and m['mean_excess']==100 and m['violation_rate']==1
    assert m['conversion_a']==m['conversion_b']==1 and m['sell_through']==.1
    assert price_of_fairness(100,80)==20
    assert price_of_fairness(100,120)==-20
    assert np.isnan(price_of_fairness(0,10))
    env.reset(stream(c,4),Scenario(np.ones((1,5)),np.zeros((1,5))))
    m=compute_episode_metrics([env.step((800,900))],c,0)
    assert m['active_days']==1 and m['violation_rate']==1
    assert np.isnan(m['paid_price_a']) and np.isnan(m['paid_price_gap'])
    assert m['conversion_a']==0


def test_statistics():
    x=np.arange(8); y=np.array([2,4,3,8,7,9,10,14.])
    r,table,pred=analyze_correlation(x,y)
    ref=stats.linregress(x,y)
    assert r['r']==pytest.approx(stats.pearsonr(x,y).statistic)
    assert r['slope']==pytest.approx(ref.slope) and r['p_value']==pytest.approx(ref.pvalue)
    assert r['t_critical']==pytest.approx(stats.t.ppf(.975,6))
    assert table.cross_product.sum()==pytest.approx(((x-x.mean())*(y-y.mean())).sum())
    np.testing.assert_allclose(pred,ref.intercept+ref.slope*x)

@pytest.mark.parametrize('x,y,status', [([1,2],[3,4],'insufficient_n'),([1,1,1],[1,2,3],'constant_x'),([1,2,3],[2,2,2],'constant_y'),([],[],'insufficient_n')])
def test_statistics_degenerate(x,y,status): assert analyze_correlation(x,y)[0]['status']==status


def test_perfect_and_missing():
    r,_,_=analyze_correlation([1,2,3,4,np.nan],[2,4,6,8,0])
    assert r['n']==4 and r['dropped']==1 and r['r_squared']==1 and r['p_value']==0
    assert np.isinf(r['t_observed'])

@pytest.mark.parametrize('kwargs',[{'stock':0},{'price_step':0},{'price_min':-1},{'price_max':450},{'seed':-1},{'alpha':0},{'gamma':2},{'epsilon_end':2},{'deltas':[-1]},{'v_a':-.1},{'u_a':float('nan')},{'penalty':-1},{'reward_scale':0},{'decay_fraction':0},{'eval_episodes':0}])
def test_validation(kwargs):
    with pytest.raises(ValueError): Config(**kwargs)


def test_epsilon_and_aggregation():
    c=Config(); assert epsilon(c,0)==1 and epsilon(c,19999)==.05
    rows=pd.DataFrame([dict(strategy='shield',delta=0,**{'lambda':0},replicate_id=0,scenario_id=i,margin=10+i*10,violation_count=i,active_days=1+i*3,violation_rate=i/4,paid_price_a=np.nan) for i in [0,1]])
    reps,summary=aggregate_metrics(rows)
    assert reps.violation_rate.iloc[0]==.125
    assert reps.pooled_violation_rate.iloc[0]==.2
    assert reps.paid_price_a_defined_count.iloc[0]==0
    assert np.isnan(summary.margin_ci_low.iloc[0])


def test_seed_independence():
    c=Config(); streams=[stream(c,1,r,d,p).integers(0,2**63) for r in range(2) for d in range(7) for p in (1,2,3)]
    assert len(set(streams))==len(streams)


def test_training_separation_and_zero_epsilon_ties(monkeypatch):
    c=Config(train_episodes=2,epsilon_start=0,epsilon_end=0)
    actions=ActionSpace(c); agent=QAgent(c,actions,'q_learning',100)
    rng=stream(c,8)
    choices={agent.select_action(State(0,500),0,rng) for _ in range(100)}
    assert len(choices)>1
    assert agent.select_action(State(0,500),0,rng,deterministic_ties=True)==0
    original=Environment.reset
    calls=[]
    def checked_reset(self,rng,scenario=None):
        calls.append(scenario)
        assert scenario is None
        return original(self,rng,scenario)
    monkeypatch.setattr(Environment,'reset',checked_reset)
    train(agent,stream(c,2),stream(c,3))
    assert len(calls)==2


def test_scenario_purchase_matches_binomial_moments():
    c=Config(horizon=1,stock=500)
    rng=stream(c,555); env=Environment(c)
    demand=[]
    for scenario in generate_scenarios(c,rng,3000):
        env.reset(rng,scenario); s=env.step((900,900)); demand.append((s.demand_a,s.demand_b))
    a=np.asarray(demand)
    np.testing.assert_allclose(a.mean(axis=0),[6.25,11.1],atol=.12)
    np.testing.assert_allclose(a.var(axis=0),[25*.25*.75,20*.555*.445],atol=.4)

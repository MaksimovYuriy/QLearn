"""Пирсон и МНК: независимая единица — повторение обучения."""
import numpy as np
from numpy.typing import ArrayLike
import pandas as pd
from scipy import stats

ASSUMPTIONS = ('X — фиксированные уровни Δ. Классический t-тест нулевого наклона условен: '
               'нужны независимые нормальные ошибки с постоянной дисперсией и линейным средним. '
               'Сетка и насыщение могут нарушать эти предпосылки. p≥α не доказывает отсутствие зависимости.')

def analyze_correlation(x: ArrayLike, y: ArrayLike, alpha: float=.05) -> tuple[dict,pd.DataFrame,np.ndarray]:
    x=np.asarray(x,dtype=float); y=np.asarray(y,dtype=float)
    if x.shape!=y.shape or x.ndim!=1: raise ValueError('x/y shape')
    valid=np.isfinite(x)&np.isfinite(y); x=x[valid]; y=y[valid]; n=len(x)
    dx=x-x.mean() if n else x; dy=y-y.mean() if n else y
    table=pd.DataFrame(dict(x=x,y=y,x_minus_mean=dx,y_minus_mean=dy,cross_product=dx*dy,x_squared_dev=dx**2,y_squared_dev=dy**2))
    sx=float(dx@dx); sy=float(dy@dy); cross=float(dx@dy)
    result=dict(n=n,dropped=int((~valid).sum()),alpha=alpha,df=n-2,r=None,r_squared=None,slope=None,intercept=None,t_observed=None,t_critical=None,p_value=None,decision='не определено',status='insufficient_n',assumptions_note=ASSUMPTIONS,
                x_mean=float(x.mean()) if n else None,y_mean=float(y.mean()) if n else None,sums={k:float(table[k].sum()) for k in table},scipy_verified=False)
    predicted=np.full(n,np.nan)
    if n<3: return result,table,predicted
    result['t_critical']=float(stats.t.ppf(1-alpha/2,n-2))
    if sx==0: result['status']='constant_x'; return result,table,predicted
    slope=cross/sx; intercept=float(y.mean()-slope*x.mean()); predicted=intercept+slope*x
    result.update(slope=slope,intercept=intercept)
    if sy==0: result['status']='constant_y'; return result,table,predicted
    r=float(np.clip(cross/np.sqrt(sx*sy),-1,1)); r2=r*r
    t=float(np.copysign(np.inf,r)) if 1-r2<1e-14 else float(r*np.sqrt((n-2)/(1-r2)))
    p=float(2*stats.t.sf(abs(t),n-2))
    sr=stats.pearsonr(x,y).statistic; lr=stats.linregress(x,y)
    if not (np.isclose(r,sr,atol=1e-12) and np.isclose(slope,lr.slope,atol=1e-10) and np.isclose(intercept,lr.intercept,atol=1e-8)): raise ArithmeticError('SciPy disagreement')
    result.update(status='ok',r=r,r_squared=r2,t_observed=t,p_value=p,scipy_verified=True,decision='отвергнуть H₀' if p<alpha else 'нет оснований отвергнуть H₀')
    return result,table,predicted

def aggregate_metrics(episodes: pd.DataFrame, alpha: float=.05) -> tuple[pd.DataFrame,pd.DataFrame]:
    keys=['strategy','delta','lambda','replicate_id']
    excluded=set(keys+['scenario_id','seed_id'])
    metrics=[k for k in episodes.select_dtypes('number') if k not in excluded]
    rows=[]
    for key,g in episodes.groupby(keys,sort=True):
        row=dict(zip(keys,key)); row['episode_count']=len(g)
        for m in metrics:
            row[m]=g[m].mean(); row[m+'_defined_count']=int(g[m].count())
        row['total_violations']=int(g.violation_count.sum()); row['total_active_days']=int(g.active_days.sum())
        row['pooled_violation_rate']=row['total_violations']/row['total_active_days']
        rows.append(row)
    reps=pd.DataFrame(rows); rows=[]
    for key,g in reps.groupby(keys[:-1],sort=True):
        row=dict(zip(keys[:-1],key))
        for m in metrics:
            vals=g[m].dropna(); n=len(vals); mean=vals.mean(); sd=vals.std(ddof=1); se=sd/np.sqrt(n) if n else np.nan
            half=stats.t.ppf(1-alpha/2,n-1)*se if n>1 else np.nan
            row.update({m+'_mean':mean,m+'_sd':sd,m+'_se':se,m+'_ci_low':mean-half,m+'_ci_high':mean+half,m+'_n':n})
        row['total_violations']=int(g.total_violations.sum()); row['total_active_days']=int(g.total_active_days.sum())
        row['pooled_violation_rate']=row['total_violations']/row['total_active_days']
        rows.append(row)
    return reps,pd.DataFrame(rows)

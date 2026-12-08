import json
from pathlib import Path
import warnings
import os
import tempfile
os.environ.setdefault('MPLCONFIGDIR',str(Path(tempfile.gettempdir())/'fair-pricing-mpl'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from .config import Config
from .environment import probability

COLORS=['#23553d','#a86439','#555555','#527f73']
LABELS={'fixed':'Общая фиксированная','q_learning':'Q-learning','penalty':'Со штрафом','shield':'Жёсткая маска'}

def plot(out: Path) -> None:
    c=Config.load(out/'config_resolved.json'); data=out/'data'; figures=out/'figures'; figures.mkdir(exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Serif','font.size':9,'axes.prop_cycle':plt.cycler(color=COLORS),'axes.grid':True,'grid.alpha':.25,'grid.linewidth':.5,'figure.facecolor':'white','axes.facecolor':'white','svg.fonttype':'none','legend.fancybox':False})
    def save(fig,name):
        fig.tight_layout()
        for ext in ('png','svg'): fig.savefig(figures/(name+'.'+ext),dpi=320,bbox_inches='tight')
        plt.close(fig)
    def read(name):
        p=data/(name+'.csv')
        if not p.exists(): warnings.warn(f'Нет данных для рисунка: {name}'); return None
        return pd.read_csv(p)
    def canvas(): return plt.subplots(figsize=(6,3.8))
    p=np.linspace(c.price_min,c.price_max,200)
    fig,ax=canvas()
    for group,n,u,v,style in [('A',c.visitors_a,c.u_a,c.v_a,'-'),('B',c.visitors_b,c.u_b,c.v_b,'--')]:
        ax.plot(p,[n*probability(x,u,v) for x in p],style,label=f'Группа {group}')
    ax.set(xlabel='Цена, руб.',ylabel='Модельный ожидаемый спрос, ед./день'); ax.legend(); save(fig,'01_group_demand')
    history=read('training_history')
    if history is not None:
        fig,ax=canvas()
        for i,(strategy,g) in enumerate(history[history.experiment=='main'].groupby('strategy')):
            avg=g.groupby('episode_end').margin.mean()
            ax.plot(avg.index,avg.values,linestyle=['-','--',':'][i],label=LABELS[strategy])
        ax.set(xlabel='Эпизод обучения (блоки ≤100)',ylabel='Средний маржинальный доход, руб.')
        ax.text(.01,.02,'Обучающие данные с исследованием',transform=ax.transAxes,fontsize=8); ax.legend(); save(fig,'02_training_curves')
    main=read('main_summary')
    if main is not None:
        x=np.arange(len(main)); labels=[LABELS[s] for s in main.strategy]
        fig,ax=canvas(); errors=(main.margin_ci_high-main.margin_mean).fillna(0)
        bars=ax.bar(x,main.margin_mean,yerr=errors,capsize=3,color=[COLORS[i] for i in x])
        for b,hatch in zip(bars,['','//','xx','..']): b.set_hatch(hatch)
        ax.set_xticks(x,labels,rotation=17,ha='right'); ax.set(ylabel='Маржинальный доход, руб.',ylim=(0,None)); save(fig,'03_strategy_margin')
        fig,axes=plt.subplots(2,1,figsize=(6,5.2))
        for ax,metric,ylabel in zip(axes,['mean_price_gap_mean','violation_rate_mean'],['Средняя разница цен, руб.','Доля нарушений']):
            ax.bar(x,main[metric],color=COLORS,hatch='//'); ax.set_xticks(x,labels,rotation=15,ha='right'); ax.set(ylabel=ylabel,ylim=(0,None))
        axes[0].axhline(c.delta,color='black',linestyle='--',linewidth=1,label=f'Δ={c.delta}'); axes[0].legend(); save(fig,'04_strategy_fairness')
    traj=read('example_trajectory')
    if traj is not None:
        fig,axes=plt.subplots(2,2,figsize=(6,5),sharex=True,sharey=True)
        for ax,(strategy,g) in zip(axes.flat,traj.groupby('strategy')):
            ax.step(g.day,g.price_a,where='post',label='A',linestyle='-'); ax.step(g.day,g.price_b,where='post',label='B',linestyle='--')
            ax.set(xlabel='День',ylabel='Цена, руб.'); ax.text(.03,.92,LABELS[strategy],transform=ax.transAxes,fontsize=8); ax.legend(loc='lower right',fontsize=8)
        save(fig,'05_price_trajectories')
    sweep=read('sweep_summary')
    if sweep is not None:
        fig,ax=canvas(); ax.errorbar(sweep.delta,sweep.margin_mean,yerr=(sweep.margin_ci_high-sweep.margin_mean).fillna(0),fmt='o--',capsize=3)
        ax.set(xlabel='Допустимая разница Δ, руб.',ylabel='Маржинальный доход, руб.'); save(fig,'06_fairness_tradeoff')
    residuals=read('regression_residuals')
    if residuals is not None:
        result=json.loads((data/'correlation.json').read_text(encoding='utf-8')); fig,ax=canvas()
        ax.scatter(residuals.delta,residuals.observed,marker='o',facecolors='none',edgecolors=COLORS[0],label='Независимые обучения')
        if result['slope'] is not None:
            xx=np.array([residuals.delta.min(),residuals.delta.max()]); ax.plot(xx,result['intercept']+result['slope']*xx,'--',label='Линейная МНК')
        ax.set(xlabel='Δ, руб.',ylabel='Средний маржинальный доход, руб.')
        if result['r'] is not None: ax.text(.02,.98,f"r={result['r']:.3f}; R²={result['r_squared']:.3f}",transform=ax.transAxes,va='top')
        ax.legend(loc='lower right'); save(fig,'07_correlation_regression')
        valid=residuals.dropna(subset=['predicted','residual'])
        if len(valid):
            fig,ax=canvas(); ax.scatter(valid.predicted,valid.residual,marker='+'); ax.axhline(0,color='black',linestyle='--',linewidth=1)
            ax.set(xlabel='Прогноз, руб.',ylabel='Остаток, руб.'); save(fig,'08_regression_residuals')
            fig,ax=canvas(); (osm,osr),(slope,intercept,_)=stats.probplot(valid.residual)
            ax.plot(osm,osr,'o',markerfacecolor='none'); ax.plot(osm,intercept+slope*osm,'--')
            ax.set(xlabel='Теоретические нормальные квантили',ylabel='Квантили остатков, руб.'); save(fig,'09_regression_qq')

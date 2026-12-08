import json
from pathlib import Path
import numpy as np
import pandas as pd
from .config import Config
from .statistics import aggregate_metrics,analyze_correlation,ASSUMPTIONS
from .metrics import price_of_fairness

def write_json(path: Path,value) -> None:
    def clean(x):
        if isinstance(x,dict): return {str(k):clean(v) for k,v in x.items()}
        if isinstance(x,(list,tuple)): return [clean(v) for v in x]
        if isinstance(x,(float,np.floating)) and not np.isfinite(x): return None
        if isinstance(x,np.generic): return x.item()
        return x
    path.write_text(json.dumps(clean(value),ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')

def analyze(out: Path) -> None:
    c=Config.load(out/'config_resolved.json'); data=out/'data'; report=out/'report'; report.mkdir(exist_ok=True)
    text=['# Фактические результаты', 'Синтетическая модель; это не наблюдения реального рынка.',
          'Профиль: '+c.profile+'. '+('Быстрый smoke-test: результаты не предназначены для выводов главы 3.' if c.profile=='quick' else 'Полный бюджет задан в config_resolved.json.'),
          'Статус запуска см. manifest.json. Ниже только фактически завершённые повторения. t-интервалы описательные и условны при соответствующих предпосылках.']
    histories=[]
    for name in ('main','sweep'):
        path=data/f'{name}_episodes.csv'
        if not path.exists(): continue
        df=pd.read_csv(path)
        if (df.remaining_stock<0).any() or (df[df.strategy=='shield'].violation_count!=0).any(): raise AssertionError('saved invariants failed')
        reps,summary=aggregate_metrics(df,c.significance)
        reps.to_csv(data/f'{name}_replicates.csv',index=False); summary.to_csv(data/f'{name}_summary.csv',index=False)
        if (data/f'{name}_training.csv').exists(): histories.append(pd.read_csv(data/f'{name}_training.csv'))
        text.extend([f'\n## Эксперимент {name}',f'Оценочных эпизодов: {len(df)}; независимых обучений/калибровок: {len(reps)}.',
                     '| Стратегия | Δ, руб. | Маржинальный доход, руб. | SD | Доля нарушений |', '|---|---:|---:|---:|---:|'])
        for _,r in summary.iterrows(): text.append(f'| {r.strategy} | {r.delta:g} | {r.margin_mean:.2f} | {r.margin_sd:.2f} | {r.violation_rate_mean:.6f} |')
        text.append(f'Всего нарушений: {int(summary.total_violations.sum())}; активных дней: {int(summary.total_active_days.sum())}. CSV: data/{name}_episodes.csv, {name}_replicates.csv, {name}_summary.csv.')
        if name=='main':
            pairs=[]
            for rep,g in reps.groupby('replicate_id'):
                reference=float(g[g.strategy=='q_learning'].margin.iloc[0])
                for _,r in g[g.strategy.isin(['penalty','shield'])].iterrows():
                    pairs.append(dict(replicate_id=rep,strategy=r.strategy,reference_strategy='q_learning',margin_difference=r.margin-reference,price_of_fairness_pct=price_of_fairness(reference,r.margin)))
            pair=pd.DataFrame(pairs); pair.to_csv(data/'main_pairwise.csv',index=False)
            for strategy,g in pair.groupby('strategy'):
                text.append(f'{strategy}: средний PoF по повторениям {g.price_of_fairness_pct.mean():.3f}%; средняя разность M_strategy−M_q_learning {g.margin_difference.mean():.2f} руб. Отрицательный PoF допустим и не доказывает свойства глобальных оптимумов.')
        else:
            result,table,predicted=analyze_correlation(reps.delta,reps.margin,c.significance)
            group_sd=reps.groupby('delta').margin.std(ddof=1).dropna()
            if len(group_sd):
                result['diagnostics']={'replicate_margin_sd_by_delta':{str(k):float(v) for k,v in group_sd.items()},
                                       'sd_min':float(group_sd.min()),'sd_max':float(group_sd.max())}
                text.append(f'Наблюдаемый SD дохода между независимыми обучениями на отдельных уровнях Δ: от {group_sd.min():.2f} до {group_sd.max():.2f} руб. Разброс оценён всего по {c.sweep_replicates} повторениям на уровень; постоянство дисперсии не установлено. Линейность оценивайте по рисункам 06–08; классическое p не является безусловным доказательством эффекта.')
            residual_means=pd.Series(reps.margin.to_numpy()-predicted).groupby(reps.delta.to_numpy()).mean()
            signs=np.sign(residual_means.dropna().to_numpy())
            signs=signs[signs!=0]
            changes=int(np.count_nonzero(signs[1:]!=signs[:-1]))
            if changes>=2:
                text.append(f'Средние остатки по последовательным уровням Δ меняют знак {changes} раза. Это диагностический признак возможной кривизны относительно прямой (рисунки 07–08), а не отдельный статистический тест. Линейность нельзя считать установленной; классическое p следует интерпретировать осторожно.')
            table.insert(0,'replicate_id',reps.replicate_id.to_numpy()); table.insert(0,'delta',reps.delta.to_numpy())
            table.to_csv(data/'correlation_calculations.csv',index=False)
            write_json(data/'correlation.json',result)
            pd.DataFrame(dict(delta=reps.delta,replicate_id=reps.replicate_id,observed=reps.margin,predicted=predicted,residual=reps.margin-predicted)).to_csv(data/'regression_residuals.csv',index=False)
            def fmt(value, digits=4):
                return 'не определено' if value is None else f'{value:.{digits}g}'
            text.append(f"Регрессия по независимым обучениям: n={result['n']}, df={result['df']}, статус {result['status']}. "
                        f"r={fmt(result['r'])}; R²={fmt(result['r_squared'])}; ŷ={fmt(result['intercept'],8)}+({fmt(result['slope'],6)})Δ, руб. "
                        f"t={fmt(result['t_observed'])}, t_crit={fmt(result['t_critical'])}, p={fmt(result['p_value'],6)}; {result['decision']}. "+ASSUMPTIONS)
            text.append('Конечное обучение может давать немонотонную зависимость от Δ. Результаты не сглажены; остатки и Q–Q-график сохранены для диагностики. Нелинейность и неодинаковая дисперсия могут ограничивать интерпретацию p.')
    if histories: pd.concat(histories,ignore_index=True).to_csv(data/'training_history.csv',index=False)
    text.append('Практические рекомендации (границы применимости модели): при обязательном лимите предлагаемых цен выбирать fixed или shield; penalty допускает нарушения и требует контроля их фактической частоты. Для торговли ограниченной партией конечный горизонт и отсутствие пополнения могут быть релевантны. Для регулярного ритейла необходимо добавить пополнение и сезонность; для цифровых товаров — пересмотреть ограничение запаса. Это предложения по адаптации модели, а не эмпирические отраслевые выводы.')
    text.append('Рисунки: figures/01–09 (доступные эксперименты). Fixed и shield обеспечивают ограничение предлагаемых цен; penalty не гарантирует его. Выбор метода требует оценки дохода, нарушений и стабильности; рекомендации по реальным отраслям требуют отдельной валидации. Модель не включает пополнение, конкуренцию, сезонность и реальные персональные признаки.')
    (report/'results.md').write_text('\n\n'.join(text).replace('|\n\n|','|\n|'),encoding='utf-8')
    (report/'methodology.md').write_text(methodology(c),encoding='utf-8')
    (report/'data_dictionary.md').write_text(dictionary(data),encoding='utf-8')

def methodology(c: Config) -> str:
    return f'''# Методика
Параметры фактического запуска: {json.dumps(c.dict(),ensure_ascii=False)}.
Вероятность покупки θ_g(p)=clip(u_g−v_g p,0,1); D_g~Binomial(N_g,θ_g).
При дефиците q_A~Hypergeometric(d_A,d_B,I), q_B=I−q_A. На оценке используются независимые U для посетителей и случайные приоритеты, эквивалентные этим распределениям.
Полное состояние (t,I); представление агента (t,ceil(I/w)). Агрегация приближённая, строгая марковость и глобальная сходимость не заявляются.
Действия — стабильное декартово произведение ценовой сетки. R=p_A q_A+p_B q_B; M=R−c(q_A+q_B).
F=|p_A−p_B|, v=max(0,F−Δ), нарушение строго F>Δ на каждом активном дне, включая дни без продаж.
Fixed выбирает общую цену по отдельной калибровке; при равенстве — меньшую.
Q-learning: Q←Q+α[r+γ max Q(next)−Q], терминальная цель r.
Penalty: r=(M−λv)/reward_scale; остальные r=M/reward_scale.
Shield ограничивает исследование, жадный выбор и максимум следующего состояния индексами F≤Δ; проверяет действие перед применением. Недопустимые Q не обнуляются.
Обучение: reset → ε-жадное действие → step → update → повтор до terminal; ε линейно уменьшается до нижней границы. Q изначально нулевая. При равных Q обучение выбирает случайный максимум; оценка — первый индекс. При ε=0 обучение также случайно разрешает равенство; оценка явно включает детерминированное разрешение равенств.
Оценка не обновляет Q; исходный M сохраняется независимо от штрафов. Во всех стратегиях A общие тестовые сценарии; обучение и калибровка независимы от них. B заново обучает каждую пару Δ–повторение на независимых потоках.
SeedSequence(master_seed,spawn_key=(experiment,replicate,delta_index,purpose[,strategy])). experiment 0=A, 1=B; purpose 0=калибровка,1=тест,2=среда обучения,3=исследование. Генератор оценки с seed=0 не расходуется: все продажи заданы сценарием, выбор детерминирован.
Статистика: сначала средние по эпизодам одного обучения, затем по независимым повторениям. SD выборочное; SE=SD/√n; CI=mean±t_(1−α/2,n−1)SE при n>1. Нарушения также суммируются, pooled rate хранится отдельно.
r=Σdxdy/√(Σdx²Σdy²), β1=Σdxdy/Σdx², β0=ȳ−β1x̄, R²=r²; t=r√((n−2)/(1−r²)), двустороннее p=2 sf_t(|t|). При идеальной зависимости t бесконечен (в JSON null, p=0); константы и n<3 имеют отдельный статус. {ASSUMPTIONS}
Модули environment/scenarios/actions реализуют модель; agents/training/evaluation — политики; experiments — протокол; statistics — чистые расчёты; plotting/reporting — артефакты. Запуск: python -m pricing_sim run --config configs/{c.profile}.json --out outputs/{c.profile}. Анализ и графики отдельно: analyze/plot --input outputs/{c.profile}.
'''

def dictionary(data: Path) -> str:
    definitions={
      'revenue':'Σ(p_A q_A+p_B q_B), руб.', 'margin':'Σ((p_A−c)q_A+(p_B−c)q_B), руб., без штрафа',
      'penalized_margin':'margin−λΣexcess только для penalty, иначе margin, руб.',
      'units_sold_a':'Σq_A, ед.','units_sold_b':'Σq_B, ед.','remaining_stock':'I₀−Σq, ед.',
      'active_days':'число активных дней τ','mean_price_gap':'Σ|p_A−p_B|/τ, руб.','max_price_gap':'максимум |p_A−p_B|, руб.',
      'violation_count':'число дней F>Δ','violation_rate':'violation_count/τ, доля','mean_excess':'Σmax(0,F−Δ)/τ, руб.',
      'offered_price_a':'средняя предложенная цена A по активным дням, руб.','offered_price_b':'средняя предложенная цена B, руб.',
      'paid_price_a':'Σp_A q_A/Σq_A, руб.','paid_price_b':'Σp_B q_B/Σq_B, руб.','paid_price_gap':'|paid_price_a−paid_price_b|, руб.',
      'conversion_a':'Σq_A/(N_A τ), доля','conversion_b':'Σq_B/(N_B τ), доля','conversion_gap':'абсолютная разница конверсий, доля','sell_through':'Σq/I₀, доля',
      'strategy':'идентификатор стратегии','delta':'лимит Δ, целые руб.','lambda':'штраф, руб./руб., 0 вне penalty','replicate_id':'независимое повторение, с 0',
      'scenario_id':'тестовый сценарий, с 0, общий между стратегиями A','seed_id':'master_seed и spawn_key тестового потока',
      'episode_count':'число оценочных эпизодов','total_violations':'точная сумма нарушений','total_active_days':'точная сумма активных дней','pooled_violation_rate':'total_violations/total_active_days',
      'experiment':'main или sweep','episode_start':'первый обучающий эпизод блока, с 0','episode_end':'последний эпизод блока, включительно','count':'число эпизодов блока','epsilon':'среднее ε блока',
      'price':'общая калибруемая цена, руб.','mean_margin':'средний маржинальный доход калибровки, руб.','calibration_episodes':'число сценариев калибровки','selected':'1 для выбранной цены, иначе 0',
      'reference_strategy':'q_learning','margin_difference':'M_strategy−M_reference по средним повторения, руб.','price_of_fairness_pct':'100(M_reference−M_strategy)/M_reference, %; NaN при M_reference≤0',
      'day':'день, с 0','stock_before':'запас до шага, ед.','stock_after':'запас после шага, ед.','price_a':'предложенная цена A, руб.','price_b':'предложенная цена B, руб.',
      'demand_a':'предъявленный спрос A, ед.','demand_b':'предъявленный спрос B, ед.','sold_a':'продажи A, ед.','sold_b':'продажи B, ед.','visitors_a':'посетители A за день','visitors_b':'посетители B за день',
      'price_gap':'|p_A−p_B|, руб.','excess':'max(0,F−Δ), руб.','violation':'1 если F>Δ, иначе 0',
      'x':'Δ, руб.','y':'средний M независимого обучения, руб.','x_minus_mean':'x−x̄, руб.','y_minus_mean':'y−ȳ, руб.',
      'cross_product':'(x−x̄)(y−ȳ), руб.²','x_squared_dev':'(x−x̄)², руб.²','y_squared_dev':'(y−ȳ)², руб.²','observed':'средний M, руб.','predicted':'β0+β1Δ, руб.','residual':'observed−predicted, руб.'}
    lines=['# Словарь данных','CSV UTF-8, запятая, десятичная точка; пустая ячейка означает неопределённое значение, в том числе нулевой знаменатель. Эпизоды заканчиваются до действий после terminal.',
           'В *_replicates метрики — средние эпизодов; *_defined_count — число определённых эпизодов. В *_summary *_mean, *_sd, *_se, *_ci_low/high, *_n — среднее, выборочное SD, SE, границы 95% t-интервала и число определённых независимых повторений. При n≤1 интервал/SD/SE пусты. Обучающие margin/penalized_margin/epsilon — средние в блоке ≤100 эпизодов, violation_count/active_days — точные суммы. Все средние цен включают дни без покупок.']
    for path in sorted(data.glob('*.csv')):
        lines.append('\n## '+path.name)
        for col in pd.read_csv(path,nrows=0).columns:
            desc=definitions.get(col)
            if desc is None:
                suffix=next((s for s in ('_defined_count','_ci_low','_ci_high','_mean','_sd','_se','_n') if col.endswith(s)),None)
                desc=(definitions.get(col[:-len(suffix)],col[:-len(suffix)])+'; '+{'_defined_count':'число определённых эпизодов','_ci_low':'нижняя граница CI','_ci_high':'верхняя граница CI','_mean':'среднее повторений','_sd':'SD повторений','_se':'SE среднего','_n':'число определённых повторений'}[suffix]) if suffix else col
            lines.append(f'- `{col}`: {desc}.')
    lines.append('\ncorrelation.json: n — независимые обучения, dropped — пропуски, alpha — уровень, df=n−2, r/r_squared — Пирсон/R², slope/intercept — наклон/свободный член МНК, t_observed/t_critical/p_value — двусторонний тест; decision/status/assumptions_note — интерпретация; x_mean/y_mean и sums — расчётные средние/суммы; scipy_verified — сверка SciPy; diagnostics — наблюдаемые SD дохода по уровням Δ и их минимум/максимум. Неопределённые/бесконечные числа в JSON — null. manifest.json содержит статус, конфигурацию, версии и схему seed; config_resolved.json — фактические параметры.')
    return '\n'.join(lines)

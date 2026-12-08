import json
from pathlib import Path
import subprocess
import sys
import pandas as pd
from PIL import Image


def test_reproducible_cli(tmp_path):
    config=tmp_path/'config.json'
    config.write_text(json.dumps(dict(profile='test',horizon=3,stock=20,train_episodes=3,eval_episodes=2,calibration_episodes=2,main_replicates=2,sweep_replicates=2,deltas=[0,1000])))
    outs=[tmp_path/'a',tmp_path/'b']
    for out in outs:
        subprocess.run([sys.executable,'-m','pricing_sim','run','--config',str(config),'--out',str(out)],check=True,capture_output=True,text=True)
        assert json.loads((out/'manifest.json').read_text())['status']=='complete'
        report=(out/'report/results.md').read_text(encoding='utf-8')
        assert '|\n\n|' not in report
        assert '| Стратегия | Δ, руб. | Маржинальный доход, руб. | SD | Доля нарушений |\n|---|' in report
        assert len(list((out/'figures').glob('*.png')))==9
        with Image.open(out/'figures/01_group_demand.png') as im: assert im.info['dpi'][0]>=300
        sweep=pd.read_csv(out/'data/sweep_episodes.csv'); assert (sweep.violation_count==0).all()
        assert (sweep.remaining_stock>=0).all()
        assert sweep.seed_id.nunique()==4
    for path in (outs[0]/'data').glob('*.csv'):
        pd.testing.assert_frame_equal(pd.read_csv(path),pd.read_csv(outs[1]/'data'/path.name))
    subprocess.run([sys.executable,'-m','pricing_sim','analyze','--input',str(outs[0])],check=True,capture_output=True)
    subprocess.run([sys.executable,'-m','pricing_sim','plot','--input',str(outs[0])],check=True,capture_output=True)
    result=subprocess.run([sys.executable,'-m','pricing_sim','run','--config',str(config),'--out',str(outs[0])],capture_output=True)
    assert result.returncode!=0

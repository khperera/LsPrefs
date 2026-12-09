"""Add research results and a fitted neighbor-median rating head; preserve atlas geometry."""
import json,numpy as np
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];path=ROOT/'dist/data/leandra.json';d=json.loads(path.read_text());r=json.loads((ROOT/'analysis/goal_runs/nested_head_results.json').read_text());choice=json.loads((ROOT/'analysis/goal_runs/final_head_choice.json').read_text());c=choice['config'];assert c['family']=='knn' and c['agg']=='median'
ids=np.array(r['rated_book_ids']);y=np.array(r['actual']);X=np.load(ROOT/'analysis'/('embeddings_'+c['space']+'.npz'))['vectors'];dist=np.maximum(2-2*X[:124]@X[ids].T,0);order=dist.argsort(1)[:,:c['k']];near=np.take_along_axis(dist,order,axis=1);weights=np.exp(-(near-near.min(1,keepdims=True))/c['temp']);ys=y[order];ix=ys.argsort(1);values=np.take_along_axis(ys,ix,axis=1);weights=np.take_along_axis(weights,ix,axis=1);p=[float(a[np.searchsorted(np.cumsum(w),w.sum()/2)]) for a,w in zip(values,weights)]
d['default_space']='encoder_'+c['space']
d['rating_head']=dict(label='Tuned median · books',config=c,candidate_scores=p,nested_mae=r['nested_selection']['mae'],fixed_config_loo_mae=r['individual_fixed_config_loo_mae'][choice['config_index']],target_mae=.25)
research=dict(target_mae=.25,nested_head_mae=r['nested_selection']['mae'],families=[dict(name=k,mae=v['mae']) for k,v in r['family_scores'].items()],configuration_count=len(r['configurations']),rated_books=49,within_quarter_star=sum(abs(a-b)<=.25 for a,b in zip(r['actual'],r['nested_selection']['predictions'])),strong_encoders=[{k:v for k,v in t.items() if k in ['model','format','mae']} for t in json.loads((ROOT/'analysis/goal_runs/strong_encoder_results.json').read_text())])
for key,file in [('strong_nested','nested_head_strong_results.json'),('aspects','aspect_head_results.json'),('screen_regression_transfer','screen_transfer_results.json')]:
 pth=ROOT/'analysis/goal_runs'/file
 if pth.exists():
  rr=json.loads(pth.read_text());research[key]=rr.get('nested_mae',rr.get('nested_selection',{}).get('mae'))
d['research_progress']=research;path.write_text(json.dumps(d,ensure_ascii=False,separators=(',',':')));(ROOT/'dist/data/modeling-research.json').write_text(json.dumps(research,indent=2));print(json.dumps(research,indent=2))

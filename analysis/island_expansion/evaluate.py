"""Nested label-free background metric ablation. No book labels fit transforms."""
import json,itertools
from pathlib import Path
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import normalize
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).parent;p=json.loads((ROOT/'dist/data/leandra.json').read_text());bs=p['books'];ids=np.array([b['id'] for b in bs if b['kind']=='Book' and b['rating'] is not None]);y=np.array([bs[i]['rating'] for i in ids]);unrated=np.array([b['id'] for b in bs if b['kind']=='Book' and b['rating'] is None]);configs=[];distances=[]
with threadpool_limits(limits=2):
 for pool,stop in [('original',414),('plus50',464),('plus250',664)]:
  bg=unrated[unrated<stop]
  for space in ['nomic_original','nomic_summary','bge_small_original','bge_small_reception']:
   X=np.load(OUT/f'{space}.npz')['vectors'];transforms=[('raw',X[ids]),('center',normalize(X[ids]-X[bg].mean(0)))]
   for dim in [8,16,32]:
    pc=PCA(dim,random_state=42).fit(X[bg]);Z=pc.transform(X[ids])
    for power in [0,.5,1]:transforms.append((f'pca{dim}_power{power}',normalize(Z/np.maximum(pc.explained_variance_,1e-8)**(power/2))))
   for transform,Z in transforms:
    D=np.maximum(2-2*Z@Z.T,0)
    for k,temp in itertools.product([3,5,9,15],[.16,.5]):configs.append(dict(pool=pool,space=space,transform=transform,k=k,temp=temp));distances.append(D)
 def pred(ci,tr,te):
  c=configs[ci];D=distances[ci][np.ix_(te,tr)];o=np.argsort(D,axis=1)[:,:c['k']];d=np.take_along_axis(D,o,axis=1);w=np.exp(-(d-d.min(1,keepdims=True))/c['temp']);v=y[tr][o];order=np.argsort(v,axis=1);v=np.take_along_axis(v,order,axis=1);w=np.take_along_axis(w,order,axis=1)
  return np.array([a[np.searchsorted(np.cumsum(z),z.sum()/2)] for a,z in zip(v,w)])
 N=len(y);C=len(configs);inner=np.zeros((C,N));preds=np.zeros((C,N))
 for outer in range(N):
  tr=np.flatnonzero(np.arange(N)!=outer);splits=[(tr[a],tr[b]) for a,b in KFold(4,shuffle=True,random_state=31415).split(tr)]
  for ci in range(C):
   inner[ci,outer]=sum(np.abs(pred(ci,a,b)-y[b]).sum() for a,b in splits)/len(tr);preds[ci,outer]=pred(ci,tr,[outer])[0]
  if outer%10==0:print('EVAL',outer,flush=True)
 result={'protocol':'49 outer leave-one-book-out folds; inner four folds select encoder, feature transform and neighbor settings. Background transforms fit only unrated books. All personal labels retained.','configurations':configs,'actual':y.tolist(),'rated_ids':ids.tolist(),'pools':{}}
 for pool in ['original','plus50','plus250']:
  rows=np.array([i for i,c in enumerate(configs) if c['pool']==pool]);choice=rows[np.argmin(inner[rows],axis=0)];pp=preds[choice,np.arange(N)];result['pools'][pool]={'mae':float(np.abs(pp-y).mean()),'predictions':pp.tolist(),'chosen':choice.tolist()}
 result['production_fixed_loo_mae']=p['rating_head']['fixed_config_loo_mae'];result['production_nested_mae']=p['rating_head']['nested_mae'];result['all_inner_losses']=inner.tolist();result['all_outer_predictions']=preds.tolist()
 (OUT/'metric_ablation.json').write_text(json.dumps(result,indent=2));p['expansion']['metric_ablation']={k:{'mae':v['mae']} for k,v in result['pools'].items()};p['expansion']['error_summary']='Background metric tests: '+', '.join(k+' '+str(round(v['mae'],3))+' stars' for k,v in result['pools'].items())+'. The existing model remains the default.';(ROOT/'dist/data/leandra.json').write_text(json.dumps(p,ensure_ascii=False,separators=(',',':')));print('RESULTS',result['pools'],flush=True)

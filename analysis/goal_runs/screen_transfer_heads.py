"""Nested cross-media transfer from movie-trained ridge heads into book ratings."""
import json,itertools,sys
from pathlib import Path
import numpy as np
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'analysis/goal_runs'))
import nested_heads as h
sys.path.insert(0,str(ROOT/'analysis'));from compare_embeddings import screen,sy
priors={};configs=[]
with threadpool_limits(limits=2):
 for name,X in h.spaces.items():
  if len(X)<414:continue
  a=X[screen];b=X[h.ids];mu=a.mean(0);ac=a-mu;bc=b-mu;K=ac@ac.T;vals,U=np.linalg.eigh(K);z=U.T@(sy-sy.mean())
  for alpha in [1.,10.,100.]:
   coef=U@(z/(np.maximum(vals,0)+alpha));prior=sy.mean()+bc@ac.T@coef;priors[name,alpha]=prior
   for mode,w in itertools.product(['offset','affine'],[0.,.25,.5,.75,1.]):configs.append(dict(space=name,alpha=alpha,mode=mode,weight=w))
   for agg in ['mean','median']:configs.append(dict(space=name,alpha=alpha,mode='residual',agg=agg))
def pred(c,tr,te):
 prior=priors[c['space'],c['alpha']];yy=h.y[tr];nn=dict(space=c['space'],k=9,temp=.5,agg='median');base=h.neighbor(nn,tr,te,yy)
 if c['mode']=='residual':
  nn['agg']=c['agg'];return np.clip(prior[te]+h.neighbor(nn,tr,te,yy-prior[tr]),.5,5)
 offset=yy.mean()-prior[tr].mean();p=prior[te]+offset
 if c['mode']=='affine':
  x=prior[tr]-prior[tr].mean();slope=np.clip(x@(yy-yy.mean())/(x@x+1),0,2);p=yy.mean()+slope*(prior[te]-prior[tr].mean())
 return np.clip((1-c['weight'])*base+c['weight']*p,.5,5)
P=np.zeros((len(configs),len(h.y)));L=np.zeros_like(P)
with threadpool_limits(limits=2):
 for i in range(len(h.y)):
  tr=np.flatnonzero(np.arange(len(h.y))!=i);splits=[(tr[a],tr[b]) for a,b in KFold(4,shuffle=True,random_state=31415).split(tr)]
  for j,c in enumerate(configs):L[j,i]=sum(np.abs(pred(c,a,b)-h.y[b]).sum() for a,b in splits)/len(tr);P[j,i]=pred(c,tr,np.array([i]))[0]
  if i%10==0:print('Transfer outer',i+1,flush=True)
chosen=L.argmin(0);p=P[chosen,np.arange(len(h.y))];out=dict(protocol='Film ridge heads train on screen labels only. Each outer book remains excluded from all offset, slope, residual fitting and inner selection. 49 leave-one-book-out folds and four training-only inner folds.',nested_mae=float(np.abs(p-h.y).mean()),actual=h.y.tolist(),predictions=p.tolist(),chosen=chosen.tolist(),configs=configs,all_predictions=P.tolist(),inner_mae=L.tolist());(ROOT/'analysis/goal_runs/screen_transfer_results.json').write_text(json.dumps(out,indent=2));print('TRANSFER NESTED',out['nested_mae'],flush=True)

"""Nested book-level validation of rating heads; no semantic coordinates change.
Outer: leave one book out. Inner: fixed four folds on outer training only.
All feature/encoder/head selections are repeated inside each outer training set.
"""
import json,sys,itertools,time
from pathlib import Path
import numpy as np
from sklearn.model_selection import KFold
from sklearn.svm import SVR
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'analysis'))
from compare_embeddings import ids,screen,y,sy
books=json.loads((ROOT/'dist/data/leandra.json').read_text())['books'];authors=np.array([books[i]['author'] for i in ids]);spaces={}
for file in sorted((ROOT/'analysis').glob('embeddings_*.npz')):spaces[file.stem.removeprefix('embeddings_')]=np.load(file)['vectors'].astype(float)
# Equal-norm feature concatenation is the average of component cosine kernels.
for name,keys in {'ensemble_reception':['bge_small_reception','nomic_reception','bge_base_reception'], 'ensemble_all':[k for k in spaces if k.endswith('reception') or k.endswith('summary')]}.items():
 spaces[name]=np.concatenate([spaces[k]/np.sqrt(len(keys)) for k in keys],axis=1)
if '--include-strong' in sys.argv:
 for file in sorted((ROOT/'analysis/goal_runs').glob('*_books.npz')):spaces[file.stem.removesuffix('_books')]=np.load(file)['vectors'].astype(float)
configs=[];kernels={};Ds={};screen_preds={}
for name,X in spaces.items():
 Xb=X[ids];S=np.clip(Xb@Xb.T,-1,1);D=np.maximum(2-2*S,0);Ds[name]=D;kernels[name,'linear']=S
 for gamma in [.5,2,8]:kernels[name,'rbf'+str(gamma)]=np.exp(-gamma*D)
 for kernel,alpha in itertools.product(['linear','rbf0.5','rbf2','rbf8'],[.01,.1,1,10,100]):configs.append(dict(family='ridge',space=name,kernel=kernel,alpha=alpha))
 for k,temp,agg in itertools.product([1,3,5,9,15],[.04,.16,.5],['mean','median']):configs.append(dict(family='knn',space=name,k=k,temp=temp,agg=agg))
 for kernel,C,eps in itertools.product(['linear','rbf2'],[.1,1,10],[.1,.4]):configs.append(dict(family='svr',space=name,kernel=kernel,C=C,epsilon=eps))
 # Screen regressor has access to screen labels only; offset uses book training mean.
 if len(X)>124:
  Dbs=np.maximum(2-2*Xb@X[screen].T,0);o=np.argsort(Dbs,axis=1)[:,:5];v=np.take_along_axis(Dbs,o,axis=1);w=np.exp(-(v-v.min(1,keepdims=True))/.16);screen_preds[name]=(w*sy[o]).sum(1)/w.sum(1)
  for weight in [.1,.25,.5,.75]:configs.append(dict(family='transfer',space=name,weight=weight))
 for weight in [.25,.5,.75]:configs.append(dict(family='author_blend',space=name,weight=weight))
configs.extend([dict(family='constant',stat='mean'),dict(family='constant',stat='median')])
def neighbor(cfg,tr,te,scores):
 D=Ds[cfg['space']][np.ix_(te,tr)];o=np.argsort(D,axis=1)[:,:min(cfg.get('k',5),len(tr))];v=np.take_along_axis(D,o,axis=1);w=np.exp(-(v-v.min(1,keepdims=True))/cfg.get('temp',.16));ys=scores[o]
 if cfg.get('agg','mean')=='mean':return (w*ys).sum(1)/w.sum(1)
 so=np.argsort(ys,axis=1);sorted_y=np.take_along_axis(ys,so,axis=1);sorted_w=np.take_along_axis(w,so,axis=1);return np.array([a[np.searchsorted(np.cumsum(b),b.sum()/2)] for a,b in zip(sorted_y,sorted_w)])
def pred(cfg,tr,te):
 yy=y[tr];f=cfg['family']
 if f=='constant':return np.full(len(te),np.mean(yy) if cfg['stat']=='mean' else np.median(yy))
 if f in ['knn','transfer','author_blend']:
  p=neighbor(cfg,tr,te,yy)
  if f=='transfer':p=(1-cfg['weight'])*p+cfg['weight']*(screen_preds[cfg['space']][te]+yy.mean()-sy.mean())
  if f=='author_blend':
   a=np.array([np.mean(yy[authors[tr]==authors[t]]) if np.any(authors[tr]==authors[t]) else p[i] for i,t in enumerate(te)]);p=(1-cfg['weight'])*p+cfg['weight']*a
  return np.clip(p,.5,5)
 K=kernels[cfg['space'],cfg['kernel']];train=K[np.ix_(tr,tr)];query=K[np.ix_(te,tr)]
 if f=='svr':return np.clip(SVR(kernel='precomputed',C=cfg['C'],epsilon=cfg['epsilon']).fit(train,yy).predict(query),.5,5)
 # Center the implicit feature space and fit an unpenalized intercept.
 col=train.mean(0);grand=train.mean();center=train-col[None,:]-col[:,None]+grand;qc=query-query.mean(1,keepdims=True)-col[None,:]+grand
 coef=np.linalg.solve(center+cfg['alpha']*np.eye(len(tr)),yy-yy.mean());return np.clip(yy.mean()+qc@coef,.5,5)
def run():
 N=len(y);C=len(configs);predictions=np.zeros((C,N));inner_losses=np.zeros((C,N));chosen=[];families=sorted(set(c['family'] for c in configs));started=time.time()
 print('Configurations',C,'spaces',len(spaces),flush=True)
 with threadpool_limits(limits=2):
  for outer in range(N):
   tr=np.flatnonzero(np.arange(N)!=outer);splits=[(tr[a],tr[b]) for a,b in KFold(4,shuffle=True,random_state=31415).split(tr)]
   for c,cfg in enumerate(configs):
    loss=0;count=0
    for a,b in splits:
     loss+=np.abs(pred(cfg,a,b)-y[b]).sum();count+=len(b)
    inner_losses[c,outer]=loss/count;predictions[c,outer]=pred(cfg,tr,np.array([outer]))[0]
   chosen.append(int(np.argmin(inner_losses[:,outer])))
   if outer%5==0:print('Outer',outer+1,'/',N,'seconds',round(time.time()-started,1),flush=True)
 selected=np.array([predictions[c,i] for i,c in enumerate(chosen)]);scores={}
 for family in families:
  choices=np.array([i for i,c in enumerate(configs) if c['family']==family]);cs=choices[np.argmin(inner_losses[choices],axis=0)];p=predictions[cs,np.arange(N)];scores[family]=dict(mae=float(np.abs(p-y).mean()),predictions=p.tolist(),chosen=cs.tolist())
 out=dict(protocol='49 outer leave-one-book-out folds; four inner folds on training books only. Encoder, format, head, and hyperparameters selected inside each outer fold. All labels retained; no outlier deletion. Frozen embeddings and feature concatenations are label-free. Author lookups use training labels only.',target_mae=.25,actual=y.tolist(),rated_book_ids=ids.tolist(),titles=[books[i]['title'] for i in ids],configurations=configs,nested_selection=dict(mae=float(np.abs(selected-y).mean()),predictions=selected.tolist(),chosen=chosen),family_scores=scores,individual_fixed_config_loo_mae=np.abs(predictions-y[None,:]).mean(1).tolist(),all_outer_predictions=predictions.tolist(),inner_mae=inner_losses.tolist(),seconds=time.time()-started)
 (ROOT/('analysis/goal_runs/nested_head_strong_results.json' if '--include-strong' in sys.argv else 'analysis/goal_runs/nested_head_results.json')).write_text(json.dumps(out,indent=2));print('NESTED',out['nested_selection']['mae'],flush=True);print({k:v['mae'] for k,v in scores.items()},flush=True)

if __name__=="__main__":run()

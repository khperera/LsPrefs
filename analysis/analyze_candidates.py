"""Unsupervised geometry, nested leave-one-out taste check, and semantic query shift."""
import json
import hashlib
import importlib.metadata
from pathlib import Path
import numpy as np
import pandas as pd
from fastembed import TextEmbedding
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE, trustworthiness

ROOT=Path(__file__).resolve().parent
df=pd.concat([pd.read_csv(ROOT/'book_profiles.tsv',sep='\t'),pd.read_csv(ROOT/'candidate_profiles.tsv',sep='\t')],ignore_index=True)
assert len(df)==124 and df.title.is_unique
model=TextEmbedding(model_name='sentence-transformers/all-MiniLM-L6-v2',cache_dir=str(ROOT/'model_cache'),threads=2)
texts=(df.genre+'. '+df.profile).tolist()
cache=ROOT/'all_book_embeddings.npy'
if cache.exists(): X=np.load(cache)
else:
    base=np.load(ROOT/'book_embeddings.npy')
    new=np.array(list(model.embed(texts[74:],batch_size=32)))
    X=np.vstack([base,new]);X/=np.linalg.norm(X,axis=1,keepdims=True);np.save(cache,X)
assert X.shape==(124,384)
sim=X@X.T
rated=np.flatnonzero(df.rating.notna());y=df.iloc[rated].rating.to_numpy()
XR=X[rated];alphas=[0.01,0.1,1,10,100]

def choose_alpha(xx,yy):
    n=len(yy);xc=xx-xx.mean(0);yc=yy-yy.mean();K=xc@xc.T
    vals,U=np.linalg.eigh(K); vals=np.maximum(vals,0)
    losses=[]
    for a in alphas:
        h=vals/(vals+a);fit=yy.mean()+U@(h*(U.T@yc))
        diag=1/n+(U*U)@h
        loo=yy-(yy-fit)/np.maximum(1-diag,1e-8)
        losses.append(np.mean(np.abs(yy-loo)))
    return alphas[int(np.argmin(losses))]

def ridge(xx,yy,query,a):
    mu=xx.mean(0);xc=xx-mu;yc=yy-yy.mean()
    w=xc.T@np.linalg.solve(xc@xc.T+a*np.eye(len(xx)),yc)
    return yy.mean()+(query-mu)@w

pred=[];base=[];knn=[];chosen=[]
for i in range(len(y)):
    keep=np.arange(len(y))!=i;xx=XR[keep];yy=y[keep]
    a=choose_alpha(xx,yy);chosen.append(a)
    pred.append(float(ridge(xx,yy,XR[i:i+1],a)[0]))
    base.append(float(yy.mean()))
    ss=xx@XR[i];idx=np.argsort(-ss)[:5];weights=np.exp((ss[idx]-ss[idx].max())/.08)
    knn.append(float(np.average(yy[idx],weights=weights)))
mae=lambda p:float(np.mean(np.abs(y-np.asarray(p))))
baseline=mae(base);ridge_mae=mae(pred);knn_mae=mae(knn)
alpha=choose_alpha(XR,y);all_pred=ridge(XR,y,X,alpha)
metrics=dict(model='sentence-transformers/all-MiniLM-L6-v2',dimensions=384,total=124,read=49,wishlist=25,candidates=50,visible_ratings=int(df.rating.notna().sum()),
             baseline_loo_mae=baseline,nested_ridge_loo_mae=ridge_mae,cosine_knn5_loo_mae=knn_mae,
             nested_ridge_spearman=float(spearmanr(y,pred).statistic),selected_ridge_alpha=alpha,
             rating_model_useful=bool(ridge_mae<baseline),
             input='Genre plus model-authored neutral description. Titles, authors and personal ratings excluded.',
             caveat='Descriptions are model-authored summaries, not full texts or independently verified publisher metadata for every title. Public ratings are not embedded or used in the fit.')
metrics['fastembed_version']=importlib.metadata.version('fastembed')
metrics['profile_input_sha256']=hashlib.sha256(json.dumps(texts,ensure_ascii=False).encode()).hexdigest()

anchors=[
 ('A realistic family story grounded in ordinary events and everyday domestic life.','A bizarre family story with eccentric characters, outrageous events and darkly absurd situations.'),
 ('A realistic workplace story about ordinary routines and familiar professional relationships.','An absurd workplace story with surreal occurrences, eccentric colleagues and playful social satire.'),
 ('A realistic relationship story about everyday love, loss and recognizable human experience.','An offbeat relationship story where love and loss unfold through impossible events and whimsical surrealism.'),
 ('A serious social novel depicting institutions through conventional realistic situations.','A darkly funny social novel exposing institutions through outrageous absurdity and satirical situations.'),
 ('A conventional coming of age story in an ordinary town with realistic characters.','A strange coming of age story in a peculiar town with grotesque characters and uncanny events.'),
 ('A realistic account of community life with ordinary encounters and straightforward events.','A playful account of community life with eccentric encounters, fantastical transformations and comic absurdity.')]
av=np.array(list(model.embed([s for pair in anchors for s in pair])))
av/=np.linalg.norm(av,axis=1,keepdims=True)
wacky=(av[1::2]-av[0::2]).mean(0);wacky/=np.linalg.norm(wacky)
np.save(ROOT/'wackiness_direction.npy',wacky)
wa=X@wacky
seed_names=['Yesteryear','The Wedding People','Blindness','Tomorrow, and Tomorrow, and Tomorrow','Geek Love','Lakewood']
seed_ids=[int(df.index[df.title.eq(t)][0]) for t in seed_names]
target=X[seed_ids].mean(0);target/=np.linalg.norm(target)
np.save(ROOT/'literary_target.npy',target)
pca=PCA(2,random_state=42);xp=pca.fit_transform(X)
xt=TSNE(n_components=2,perplexity=18,metric='cosine',init='pca',learning_rate='auto',random_state=42,max_iter=1500,method='exact').fit_transform(X)
metrics['pca_variance_explained']=pca.explained_variance_ratio_.tolist()
metrics['tsne_trustworthiness_k5']=float(trustworthiness(X,xt,n_neighbors=5,metric='cosine'))
metrics['target_seed_titles']=seed_names
metrics['wackiness_anchor_pairs']=anchors
queries=[]
for lam in np.arange(0,.601,.05):
    q=target+lam*wacky;q/=np.linalg.norm(q);scores=X@q
    queries.append(dict(strength=round(float(lam),2),pca=pca.transform(q[None])[0].round(5).tolist(),scores=scores.round(5).tolist()))
records=[]
public=json.loads((ROOT/'public_ratings.json').read_text())['ratings']
for i,row in df.iterrows():
    item={k:(None if pd.isna(v) else v) for k,v in row.items()}
    item.update(id=int(i),pca=xp[i].round(5).tolist(),tsne=xt[i].round(5).tolist(),wacky_projection=round(float(wa[i]),5),
                exploratory_rating=round(float(all_pred[i]),3),
                title_tentative=row.title in ['Anxious People','The Marriage Portrait'],
                neighbors=[dict(id=int(j),cosine=round(float(sim[i,j]),4)) for j in np.argsort(-sim[i]) if j!=i])
    item['public_rating']=public.get(row.title,{}).get('rating')
    item['public_rating_url']=public.get(row.title,{}).get('url')
    records.append(item)
result=dict(books=records,metrics=metrics,queries=queries,target_pca=pca.transform(target[None])[0].round(5).tolist())
(ROOT/'all_book_map_data.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
pd.DataFrame(dict(title=df.iloc[rated].title,actual=y,baseline=base,nested_ridge=pred,knn5=knn)).to_csv(ROOT/'validation.csv',index=False)
out=df.copy();out['wackiness_projection']=wa;out['exploratory_rating']=all_pred;out.to_csv(ROOT/'all_books.csv',index=False)
print(json.dumps(metrics,indent=2),flush=True)
for query in [queries[0],queries[6],queries[-1]]:
    ids=np.flatnonzero(df.status.eq('Candidate'));order=sorted(ids,key=lambda i:-query['scores'][i])[:12]
    print('SHIFT',query['strength'],[(df.iloc[i].title,round(query['scores'][i],3),round(float(wa[i]),3),round(float(all_pred[i]),2)) for i in order],flush=True)

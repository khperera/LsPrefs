"""Frozen semantic atlas extension. Personal ratings never enter layouts or clustering."""
import json,os,ast,re
from pathlib import Path
import numpy as np
from fastembed import TextEmbedding
from sklearn.preprocessing import normalize
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE,trustworthiness
from sklearn.cluster import HDBSCAN
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import silhouette_score,pairwise_distances
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits
import umap
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).parent
p=json.loads((OUT/'baseline.json').read_text());bs=p['books'];oldn=len(bs)
rows=json.loads((ROOT/'research/genre50.json').read_text())+json.loads((ROOT/'research/genre200.json').read_text())
assert len(rows)==250
canon=lambda t:re.sub(r'[^a-z0-9]','',t.lower())
seen={canon(b['title']) for b in bs if b['kind']=='Book'}
for n,r in enumerate(rows):
 assert canon(r['title']) not in seen,r['title'];seen.add(canon(r['title']))
 b=dict(r,id=len(bs),kind='Book',status='Candidate',rating=None,profile=r['summary'],public_rating=None,cohort='Genre tour 50' if n<50 else 'Genre tour 200',reception_sources=r.get('sources',[]),spaces={},neighbors_by_space={})
 bs.append(b)
ids=np.array([b['id'] for b in bs if b['kind']=='Book']);rated=np.array([b['id'] for b in bs if b['kind']=='Book' and b['rating'] is not None]);screen=np.array([b['id'] for b in bs if b['kind']!='Book']);labeled=np.r_[rated,screen];cand=np.array([b['id'] for b in bs if b['status']=='Candidate']);y=np.array([bs[i]['rating'] for i in rated]);sy=np.array([bs[i]['rating'] for i in screen]);N=len(bs)
models={'nomic':'nomic-ai/nomic-embed-text-v1.5-Q','minilm':'sentence-transformers/all-MiniLM-L6-v2','bge_small':'BAAI/bge-small-en-v1.5','bge_base':'BAAI/bge-base-en-v1.5'}
Xall={};directions={}
anchors=p['metrics']['wackiness_anchor_pairs']; seeds=[next(b['id'] for b in bs if b['title']==t) for t in p['metrics']['target_seed_titles']]
def score(X,tr,yy,te,k=5,temp=.16,median=False):
 D=np.maximum(2-2*X[te]@X[tr].T,0);o=np.argsort(D,axis=1)[:,:k];d=np.take_along_axis(D,o,axis=1);w=np.exp(-(d-d.min(1,keepdims=True))/temp);v=yy[o]
 if not median:return (v*w).sum(1)/w.sum(1)
 order=np.argsort(v,axis=1);v=np.take_along_axis(v,order,axis=1);w=np.take_along_axis(w,order,axis=1)
 return np.array([a[np.searchsorted(np.cumsum(z),z.sum()/2)] for a,z in zip(v,w)])
for model,name in models.items():
 print('MODEL',model,flush=True);encoder=TextEmbedding(model_name=name,cache_dir=os.environ['LSPREFS_MODEL_CACHE'],threads=2)
 prefix='clustering: ' if model=='nomic' else ''
 checktexts=json.loads((ROOT/'analysis/embedding_inputs_original.json').read_text())[:16];check=normalize(np.array(list(encoder.embed([prefix+t for t in checktexts],batch_size=16))));oldcheck=np.load(ROOT/f'analysis/embeddings_{model}_original.npz')['vectors'][:16];assert np.min(np.sum(check*oldcheck,axis=1))>.999,('Encoder compatibility',model)
 av=normalize(np.array(list(encoder.embed([prefix+s for pair in anchors for s in pair]))));direction=normalize((av[1::2]-av[0::2]).mean(0)[None])[0];directions[model]=direction
 for fmt in ['original','summary','reception']:
  key=model+'_'+fmt;f=OUT/f'{key}.npz'
  if f.exists():X=np.load(f)['vectors']
  else:
   texts=[b['genre']+'. '+(b['summary'] if fmt=='original' else 'Summary: '+b['summary'])+(' Common praises: '+b['praises'] if fmt=='reception' and b.get('praises') else '')+(' Common criticisms: '+b['criticisms'] if fmt=='reception' and b.get('criticisms') else '') for b in bs[oldn:]]
   X=np.vstack([np.load(ROOT/f'analysis/embeddings_{key}.npz')['vectors'],normalize(np.array(list(encoder.embed([prefix+s for s in texts],batch_size=16))))]);np.savez_compressed(f,vectors=X,texts=texts)
  Xall[key]=X
  space='encoder_'+key;target=normalize(X[seeds].mean(0)[None])[0];queries=normalize(np.array([target+q['strength']*direction for q in p['queries']]))
  with threadpool_limits(limits=2):
   pc=PCA(2,random_state=42).fit(X[ids]);xp=pc.transform(X);xt=TSNE(n_components=2,perplexity=25,metric='cosine',init='pca',learning_rate='auto',random_state=42,max_iter=1000).fit_transform(X)
   ds=np.sqrt(np.maximum(2-2*X@X[labeled].T,0))
   for i,b in enumerate(bs):
    b['spaces'][space]={'pca':xp[i].round(5).tolist(),'tsne':xt[i].round(5).tolist()};o=[j for j in np.argsort(ds[i]) if labeled[j]!=i][:5];b['neighbors_by_space'][space]=[dict(id=int(labeled[j]),distance=round(float(ds[i,j]),5)) for j in o]
   for qi,q in enumerate(p['queries']):q['spaces'][space]=dict(pca=pc.transform(queries[qi:qi+1])[0].round(5).tolist(),distances={str(j):round(float(v),5) for j,v in zip(cand,np.sqrt(np.maximum(2-2*X[cand]@queries[qi],0)))})
   bp=score(X,rated,y,ids);sp=score(X,screen,sy,ids)+y.mean()-sy.mean();cp={}
   for k,values in dict(book_only=bp,pooled=score(X,labeled,np.r_[y,sy],ids),balanced=.75*bp+.25*sp).items():
    a=[None]*N
    for i,v in zip(ids,values):a[i]=round(float(v),4)
    cp[k]=a
   p['embedding_trials'][space]['candidate_scores']=cp;p['view_metrics'][space]={'pca_variance_explained':pc.explained_variance_ratio_.tolist(),'tsne_trustworthiness_k5':float(trustworthiness(X,xt,n_neighbors=5,metric='cosine'))}
  print(key,flush=True)
 del encoder
# Apply the already fitted legacy transforms; no new labels fit these maps.
X=Xall['minilm_original'];target=normalize(X[seeds].mean(0)[None])[0];queries=normalize(np.array([target+q['strength']*directions['minilm'] for q in p['queries']]))
for space in ['semantic','metric_books','metric_with_movies','repulsion_books','repulsion_with_movies']:
 if space=='semantic':Z=X;Q=queries
 else:
  T=np.load(ROOT/f'analysis/{space}_transform.npy');beta=p['validation']['final_configs'][space]['parameters'][2]
  Z=np.hstack([X if space.startswith('repulsion') else np.sqrt(1-beta)*X,np.sqrt(beta)*X@T]);Q=np.hstack([queries if space.startswith('repulsion') else np.sqrt(1-beta)*queries,np.sqrt(beta)*queries@T])
 with threadpool_limits(limits=2):
  pc=PCA(2,random_state=42).fit(Z[ids]);xp=pc.transform(Z);xt=TSNE(n_components=2,perplexity=25,metric='euclidean',init='pca',learning_rate='auto',random_state=42,max_iter=1000).fit_transform(Z)
  ds=pairwise_distances(Z,Z[labeled])
  for i,b in enumerate(bs):
   b['spaces'][space]={'pca':xp[i].round(5).tolist(),'tsne':xt[i].round(5).tolist()};o=[j for j in np.argsort(ds[i]) if labeled[j]!=i][:5];b['neighbors_by_space'][space]=[dict(id=int(labeled[j]),distance=round(float(ds[i,j]),5)) for j in o]
  for qi,q in enumerate(p['queries']):q['spaces'][space]=dict(pca=pc.transform(Q[qi:qi+1])[0].round(5).tolist(),distances={str(j):round(float(v),5) for j,v in zip(cand,np.linalg.norm(Z[cand]-Q[qi],axis=1))})
  p['view_metrics'][space]={'pca_variance_explained':pc.explained_variance_ratio_.tolist(),'tsne_trustworthiness_k5':float(trustworthiness(Z,xt,n_neighbors=5))}
p['semantic_screen']['candidate_scores']=p['embedding_trials']['encoder_minilm_original']['candidate_scores']
X=Xall['nomic_original'];pred=score(X,rated,y,ids,9,.5,True);a=[None]*N
for i,v in zip(ids,pred):a[i]=float(v)
p['rating_head']['candidate_scores']=a
# Label-free UMAP maps, with and without added reference books. Controls select frozen fits.
p['island_maps']={};p['island_queries']={};reports=[];target=normalize(X[seeds].mean(0)[None])[0];nqueries=normalize(np.array([target+q['strength']*directions['nomic'] for q in p['queries']]))
for pool,extra in [('original',0),('plus50',50),('plus250',250)]:
 fitids=np.r_[np.arange(oldn),np.arange(oldn,oldn+extra)];XX=X[fitids];views={};qviews={}
 for tight,md,rep in [('gentle',.15,1.),('tight',.025,1.5),('bold',0.,2.2)]:
  with threadpool_limits(limits=2):
   u=umap.UMAP(n_neighbors=12,min_dist=md,spread=1,repulsion_strength=rep,n_components=2,metric='cosine',random_state=42,n_jobs=1,n_epochs=600);coords=u.fit_transform(XX)
  full=np.zeros((N,2));full[fitids]=coords
  if len(fitids)<N:full[len(fitids):]=u.transform(X[len(fitids):])
  core=np.arange(74);hd=pairwise_distances(X[core],metric='cosine');ld=pairwise_distances(full[core]);hn=np.argsort(hd,axis=1)[:,1:6];ln=np.argsort(ld,axis=1)[:,1:6];overlap=float(np.mean([len(set(a)&set(b))/5 for a,b in zip(hn,ln)]));views[tight]=full.round(5).tolist();qviews[tight]=u.transform(nqueries).round(5).tolist();reports.append(dict(pool=pool,layout=tight,original74_neighbor_recall=overlap,original74_trustworthiness=float(trustworthiness(X[core],full[core],n_neighbors=5,metric='cosine')),trustworthiness=float(trustworthiness(XX,coords,n_neighbors=5,metric='cosine'))))
  print('UMAP',pool,tight,reports[-1]['trustworthiness'],flush=True)
 p['island_maps'][pool]=views;p['island_queries'][pool]=qviews
# Clusters found in 12 semantic dimensions, never in exaggerated 2D display.
Z=PCA(12,random_state=42).fit_transform(X);groups=[]
for kind,ii in [('Book',ids),('Film / TV',screen)]:
 labels=HDBSCAN(min_cluster_size=8 if kind=='Book' else 10,min_samples=3).fit_predict(Z[ii]);print('CLUSTERS',kind,np.unique(labels,return_counts=True),flush=True)
 for lab in sorted(set(labels)-{-1}):
  jj=ii[labels==lab];center=normalize(X[jj].mean(0)[None])[0];reps=jj[np.argsort(-(X[jj]@center))[:6]];groups.append(dict(id=len(groups),kind=kind,member_ids=jj.tolist(),representative_ids=reps.tolist()))
p['islands']={'groups':groups,'method':'HDBSCAN in 12 PCA dimensions of frozen Nomic descriptions. Personal ratings excluded.'}
p['expansion']={'added':250,'previous50':50,'new200':200,'layout_trials':reports,'default_pool':'original'}
p['metrics'].update(total=N,book_count=len(ids),candidates=len(cand));p['catalog_count']=N
p['display_defaults'].update(projection='islands',island_pool='plus250',island_tightness='tight',map_scope='tour250',heat=True,heat_source='books',show_owned_books=True,blend_references=True)
p['research_coverage']={k:sum(bool(b.get(v)) for b in bs) for k,v in dict(praises='praises',criticisms='criticisms',sources='reception_sources').items()};p['research_coverage']['total']=len(bs)
(OUT/'layout_report.json').write_text(json.dumps(reports,indent=2));(ROOT/'dist/data/leandra.json').write_text(json.dumps(p,ensure_ascii=False,separators=(',',':')))
print('SAVED',N,len(ids),len(cand),flush=True)

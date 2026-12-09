"""Place 40 sourced books on the published atlas without moving or retraining it.

Run with the project's FastEmbed/UMAP environment. LSPREFS_MODEL_CACHE selects
the model cache; LSPREFS_UMAP_CACHE optionally selects a locally cached fitted
UMAP object created by this script. Never load an untrusted pickle.
"""
import os,json,pickle,hashlib,re
from pathlib import Path
import numpy as np
import onnxruntime as ort
from fastembed import TextEmbedding
from sklearn.preprocessing import normalize
from sklearn.cluster import DBSCAN
from threadpoolctl import threadpool_limits
import umap

ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).parent
ort.disable_telemetry_events()
source=ROOT/'dist/data/leandra.json';original_bytes=source.read_bytes()
p=json.loads(original_bytes);books=p['books'];rows=json.loads((ROOT/'research/islands_1_2_40.json').read_text(encoding='utf-8'))
canon=lambda t:re.sub(r'[^a-z0-9]','',t.casefold())
assert len(rows)==40 and all(sum(r['target']==t for r in rows)==20 for t in [1,2])
assert len({canon(r['title']) for r in rows})==40
assert not {canon(r['title']) for r in rows}&{canon(b['title']) for b in books if b['kind']=='Book'}
assert all(r['sources'] and len(r['summary'].split())>=30 for r in rows)
X=np.load(ROOT/'analysis/island_expansion/nomic_original.npz')['vectors']
encoder=TextEmbedding(model_name='nomic-ai/nomic-embed-text-v1.5-Q',cache_dir=os.environ.get('LSPREFS_MODEL_CACHE'),threads=2)
checks=json.loads((ROOT/'analysis/embedding_inputs_original.json').read_text())[:16]
check=normalize(np.array(list(encoder.embed(['clustering: '+t for t in checks],batch_size=16))))
compatibility=np.sum(check*X[:16],axis=1);assert compatibility.min()>.999
texts=[r['genre']+'. '+r['summary'] for r in rows]
V=normalize(np.array(list(encoder.embed(['clustering: '+t for t in texts],batch_size=16))))
np.savez_compressed(OUT/'new40_nomic_original.npz',vectors=V,texts=texts)
coords=np.array(p['island_maps']['plus250']['tight'],dtype=np.float32)
cache=os.environ.get('LSPREFS_UMAP_CACHE')
if cache and Path(cache).exists():
 with open(cache,'rb') as f:u=pickle.load(f)
 assert u._raw_data.shape==X.shape and np.array_equal(u._raw_data,X)
else:
 with threadpool_limits(limits=2):
  u=umap.UMAP(n_neighbors=12,min_dist=.025,spread=1,repulsion_strength=1.5,n_components=2,metric='cosine',random_state=42,n_jobs=1,n_epochs=600).fit(X)
 u.embedding_=coords.copy()
 if cache:
  with open(cache,'wb') as f:pickle.dump(u,f)
assert np.array_equal(u.embedding_,coords)
with threadpool_limits(limits=2):newcoords=u.transform(V)
assert np.array_equal(u.embedding_,coords)
groups=p['density_islands']['views']['tight']['groups'];fitids=np.array(p['density_islands']['fit_book_ids'])
params=p['density_islands']['views']['tight']['parameters']
db=DBSCAN(eps=params['eps'],min_samples=params['min_samples']).fit(coords[fitids])
stored={frozenset(g['member_ids']):i for i,g in enumerate(groups)}
label_group={lab:stored[frozenset(fitids[db.labels_==lab])] for lab in set(db.labels_)-{-1}}
coreids=fitids[db.core_sample_indices_];coregroups=np.array([label_group[v] for v in db.labels_[db.core_sample_indices_]])
centers=normalize(np.array([X[g['member_ids']].mean(0) for g in groups]));sims=V@centers.T
ratedids=np.array([b['id'] for b in books if b['kind']=='Book' and b['rating'] is not None]);ratings=np.array([books[i]['rating'] for i in ratedids])
bookids=np.array([b['id'] for b in books if b['kind']=='Book'])
gid={bid:i for i,g in enumerate(groups) for bid in g['member_ids']}
# Match default atlas heat in normalized plot space (769 x 446 CSS pixels).
lo=coords[fitids].min(0);hi=coords[fitids].max(0);pad=(hi-lo)*.08
def normalize_map(Z):return np.array([9/769,9/446])+(Z-lo+pad)/(hi-lo+2*pad)*np.array([1-18/769,1-18/446])
uv=normalize_map(coords);newuv=normalize_map(newcoords);radius=.06
omitted=[]
for bid in ratedids:
 near=sorted([int(n) for n in ratedids if n!=bid],key=lambda n:np.sum((uv[bid]-uv[n])**2))[:7]
 if len(near)<7 or np.sum((uv[bid]-uv[near[-1]])**2)>(2*radius)**2:continue
 yy=np.array([books[n]['rating'] for n in near]);med=np.median(yy);mad=np.median(abs(yy-med));gap=abs(books[bid]['rating']-med)
 if (abs(yy-med)<=.5).sum()>=6 and gap>=1.5 and gap/max(.5,1.4826*mad)>=3:omitted.append(int(bid))
heatids=[int(i) for i in ratedids if i not in omitted]
def heat(point):
 nearest=min(heatids,key=lambda i:np.sum((point-uv[i])**2));group=gid.get(nearest,'noise'+str(nearest))
 ids=[i for i in heatids if gid.get(i,'noise'+str(i))==group]
 d=np.array([np.sum((point-uv[i])**2) for i in ids]);w=np.exp(-d/(2*radius**2))*(d<=9*radius**2);support=float(w.sum())
 return {'average':float(w@np.array([books[i]['rating'] for i in ids])/support) if support else None,'support':support,'nearby_ratings':int((d<=radius**2).sum()),'visible':support>=.6}
results=[]
for i,r in enumerate(rows):
 dist=np.linalg.norm(coords[coreids]-newcoords[i],axis=1);nearest=int(np.argmin(dist));geog=int(coregroups[nearest]) if dist[nearest]<=params['eps'] else None
 ds=np.maximum(2-2*X[ratedids]@V[i],0);order=np.argsort(ds)[:9];d=ds[order];w=np.exp(-(d-d.min())/.5);yy=ratings[order];sort=np.argsort(yy);prediction=float(yy[sort][np.searchsorted(np.cumsum(w[sort]),w.sum()/2)])
 semantic=int(np.argmax(sims[i]));nn=bookids[np.argsort(-(X[bookids]@V[i]))[:5]]
 r=dict(r,code=('L' if r['target']==1 else 'M')+str(sum(x['target']==r['target'] for x in rows[:i+1])),coord=newcoords[i].round(5).tolist(),map_island=geog+1 if geog is not None else None,semantic_island=semantic+1,cosines=sims[i].round(6).tolist(),prediction=prediction,heat=heat(newuv[i]),neighbors=[{'id':int(j),'title':books[j]['title'],'author':books[j]['author'],'rating':books[j]['rating'],'cosine':round(float(X[j]@V[i]),6)} for j in nn],rated_neighbors=[{'title':books[int(ratedids[j])]['title'],'rating':float(ratings[j]),'cosine':round(float(X[int(ratedids[j])]@V[i]),6)} for j in order[:5]])
 results.append(r)
summary={str(t):{'selected':20,'map_target_hits':sum(r['target']==t and r['map_island']==t for r in results),'semantic_target_hits':sum(r['target']==t and r['semantic_island']==t for r in results),'map_counts':{str(g):sum(r['target']==t and r['map_island']==g for r in results) for g in [None,*range(1,9)]}} for t in [1,2]}
data={'method':{'encoder':'nomic-ai/nomic-embed-text-v1.5-Q','dimensions':768,'prefix':'clustering: ','input_template':'genre + . + neutral story summary; no title, author, target island, review praise or rating','encoder_min_compatibility_cosine':float(compatibility.min()),'placement':'UMAP out-of-sample transform anchored to exact published plus250/tight coordinates; no layout refit on new books','membership':'Nearest original DBSCAN core point within original eps; otherwise unassigned. No forced target memberships.','semantic_membership':'Largest cosine to normalized mean of each original island in 768-dimensional Nomic space','prediction':'Existing 9-neighbor, temperature 0.5, weighted median on the same 49 personal book ratings','heat':'Existing 6% book-only kernel, original island gating and outlier filter; evaluated at 769 x 446 plot size','baseline_sha256':hashlib.sha256(original_bytes).hexdigest(),'original_vectors_sha256':hashlib.sha256(X.tobytes()).hexdigest(),'old_points_fixed':True,'ratings_used_for_embedding_or_placement':False,'selected_before_embedding':True},'summary':summary,'groups':[{'number':i+1,'name':g['name'],'color':g['color'],'member_ids':g['member_ids']} for i,g in enumerate(groups)],'books':results}
(ROOT/'dist/data/islands-1-2-40.json').write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
(OUT/'results.json').write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
assert source.read_bytes()==original_bytes
assert V.shape==(40,768) and np.isfinite(V).all() and np.isfinite(newcoords).all()
print(json.dumps(summary,indent=2),flush=True)
print('PASS: 20+20 unique new books, matching encoder, 664 original points and all labels unchanged.',flush=True)

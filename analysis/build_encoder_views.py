"""Add frozen encoder comparison views to the browser payload."""
import ast,json,re,hashlib
from pathlib import Path
import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE,trustworthiness
from threadpoolctl import threadpool_limits
from fastembed import TextEmbedding
from compare_embeddings import ROOT,CACHE,MODELS,normalize,predict,ids,screen,y,sy
p=ROOT/'dist/data/leandra.json';payload=json.loads(p.read_text());books=payload['books'];report=json.loads((ROOT/'analysis/embedding_comparison.json').read_text());notes={r['id']:r for f in (ROOT/'research').glob('*output.json') for r in json.loads(f.read_text())}
for b in books:
 r=notes[b['id']];b.update(summary=r['summary'],praises=r.get('praises',''),criticisms=r.get('criticisms',''),reception_sources=r.get('sources',[]))
source=ast.parse((ROOT/'analysis/analyze_candidates.py').read_text());anchors=next(ast.literal_eval(n.value) for n in source.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='anchors' for t in n.targets))
seeds=['Yesteryear','The Wedding People','Blindness','Tomorrow, and Tomorrow, and Tomorrow','Geek Love','Lakewood'];seed_ids=[b['id'] for b in books if b['title'] in seeds and b['kind']=='Book'];candidate_ids=[b['id'] for b in books if b['status']=='Candidate'];rated=np.r_[ids,screen]
comparison=[];payload['embedding_trials']={};anchor_cache={}
labels={'minilm':'MiniLM','bge_small':'BGE Small','bge_base':'BGE Base','nomic':'Nomic'};flabels={'original':'Story profiles','summary':'STE summaries','reception':'Summary + praise + criticism'}
for result in report['results']:
 key,fmt=result['key'],result['format'];space='encoder_'+key+'_'+fmt;X=np.load(ROOT/'analysis'/f'embeddings_{key}_{fmt}.npz')['vectors'];name=labels[key]+' · '+flabels[fmt]
 if key not in anchor_cache:
  model=TextEmbedding(model_name=MODELS[key],cache_dir=str(CACHE),threads=2);a=[s for pair in anchors for s in pair];a=['clustering: '+t for t in a] if key=='nomic' else a;av=normalize(np.array(list(model.embed(a,batch_size=16))));direction=(av[1::2]-av[0::2]).mean(0);direction/=np.linalg.norm(direction);anchor_cache[key]=direction;del model
 direction=anchor_cache[key];target=X[seed_ids].mean(0);target/=np.linalg.norm(target)
 with threadpool_limits(limits=2):
  pca=PCA(2,random_state=42).fit(X[:124]);xp=pca.transform(X)
  xt=TSNE(n_components=2,perplexity=25,metric='cosine',init='pca',learning_rate='auto',random_state=42,max_iter=1250,method='barnes_hut').fit_transform(X)
  distances=np.maximum(2-2*X@X[rated].T,0)
  for i,b in enumerate(books):
   b['spaces'][space]={'pca':xp[i].round(5).tolist(),'tsne':xt[i].round(5).tolist()}
   near=sorted([(int(j),float(distances[i,k])) for k,j in enumerate(rated) if j!=i],key=lambda v:v[1])[:5]
   b['neighbors_by_space'][space]=[dict(id=j,distance=round(np.sqrt(d),5)) for j,d in near]
  for q in payload['queries']:
   query=target+q['strength']*direction;query/=np.linalg.norm(query);ds=np.sqrt(np.maximum(2-2*X[candidate_ids]@query,0));q['spaces'][space]=dict(pca=pca.transform(query[None])[0].round(5).tolist(),distances={str(j):round(float(d),5) for j,d in zip(candidate_ids,ds)})
  bpred=predict(X[ids],y,X[:124]);spred=predict(X[screen],sy,X[:124])+y.mean()-sy.mean();cpred=dict(book_only=bpred.round(4).tolist(),pooled=predict(X[rated],np.r_[y,sy],X[:124]).round(4).tolist(),balanced=(.75*bpred+.25*spred).round(4).tolist())
  vm=dict(pca_variance_explained=pca.explained_variance_ratio_.tolist(),tsne_trustworthiness_k5=float(trustworthiness(X,xt,n_neighbors=5,metric='cosine')))
 payload['view_metrics'][space]=vm;payload['embedding_trials'][space]=dict(label=name,model=result['model'],format=fmt,dimensions=result['dimensions'],scores=result['scores'],screen_mae=result['screen_mae'],candidate_scores=cpred)
 comparison.append(dict(space=space,label=name,dimensions=result['dimensions'],**{k:v['mae'] for k,v in result['scores'].items()},screen_mae=result['screen_mae']))
 print(name,flush=True)
# Choose the lowest book-only leave-one-out error; preserve every trial for review.
best=min(comparison,key=lambda r:r['book_only']);payload['default_space']=('encoder_'+payload['rating_head']['config']['space']) if payload.get('rating_head') else best['space'];payload['encoder_comparison']=comparison;payload['research_coverage']=dict(total=len(notes),praises=sum(bool(r.get('praises')) for r in notes.values()),criticisms=sum(bool(r.get('criticisms')) for r in notes.values()),sources=sum(bool(r.get('sources')) for r in notes.values()))
payload['model_selection']=dict(criterion='Lowest book-only leave-one-out MAE across the 12 encoder/input trials',selected=best,baseline_mae=report['results'][0]['baseline_mae'],book_count=49)
p.write_text(json.dumps(payload,ensure_ascii=False,separators=(',',':')))
(ROOT/'dist/data/reception.json').write_text(json.dumps(list(notes.values()),ensure_ascii=False,indent=2));(ROOT/'dist/data/embedding-comparison.json').write_text(json.dumps(dict(trials=comparison,selection=payload['model_selection'],coverage=payload['research_coverage']),indent=2))
print('Selected:',best,flush=True)

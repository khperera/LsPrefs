"""Iterative name search: embed the exact displayed name in the frozen Nomic space.
No book vectors, memberships, projections, or personal ratings are changed.
"""
import os,json,re
from pathlib import Path
import numpy as np
from sklearn.preprocessing import normalize
import onnxruntime as ort
ort.disable_telemetry_events()
from fastembed import TextEmbedding
ROOT=Path(__file__).resolve().parents[2]; OUT=Path(__file__).parent
p=json.loads((ROOT/'dist/data/leandra.json').read_text()); X=normalize(np.load(OUT/'nomic_original.npz')['vectors']);bs=p['books']
model=TextEmbedding(model_name='nomic-ai/nomic-embed-text-v1.5-Q',cache_dir=os.environ['LSPREFS_MODEL_CACHE'],threads=2)
cache={}; vectors={}
def embed(names):
 missing=sorted(set(names)-set(vectors))
 if missing:
  vals=normalize(np.array(list(model.embed(['clustering: '+s for s in missing],batch_size=32))))
  vectors.update(zip(missing,vals))
 return np.array([vectors[n] for n in names])
# Readable starting vocabulary. These are proposals, never assigned labels.
stems=['Family Sagas','Family Saga','Memoir and Memory','Memoir','Magic and Adventure','Murder Mystery','Nonfiction History','Family Drama','Personal Drama','Social Drama','Comedy and Ambition','Political Drama','Family and Belonging','Family Secrets','Outsiders and Belonging','Lives Across Generations','Love and Loss','Memory and Identity','Childhood Memories','Surviving Childhood','Family Memoirs','Memoirs of Survival','True Lives','Magic and Kingdoms','Epic Fantasy','Magic and Power','Fantasy Adventures','War and Magic','Supernatural Horror','Fear and Folklore','Haunted Lives','Uncanny Horror','Monsters and Survival','Cosmic Horror','Future Societies','Alien Worlds','Science Fiction','Space and Society','Dystopian Futures','Power and Survival','Love and Relationships','Romance and Longing','Love Across Time','Romantic Entanglements','Second Chance Romance','Murder and Mystery','Detective Mysteries','Crime and Secrets','Crime and Investigation','Murder Investigations','History and Power','Science and History','Politics and Society','Nonfiction Discoveries','Social History','Friendship and New Beginnings','Community and Connection','Literary Lives','Literary Family Sagas','War and Memory','Crime and Corruption','Noir Crime','Blackmail and Betrayal','Spies and Secrets','Espionage Thrillers','Science Fantasy Adventures','Family, Memory and Belonging','Magic, Dragons and Politics','Love, Loss and Longing','Literary Lives and Memory','History, Science and Power','Memoirs of Family Survival','Mystery and Investigation','Horror and Folklore','Survival Adventures','Surreal Adventures','Coming of Age','Fantasy and Friendship','Animated Adventures','Romantic Comedy','Relationships and Comedy','Suspense and Survival','Horror and Suspense','Ambition and Society','Social Satire','Satire and Belonging','Dark Comedy','Identity and Transformation']
suffixes=['',' Island',' Isles',' Shores',' Bay']
base=[s+z for s in stems for z in suffixes]
sets=[('semantic',p['islands']['groups'])]+[(v,d['groups']) for v,d in p['density_islands']['views'].items()]
report=[]
for view,allgroups in sets:
 for kind in sorted({g['kind'] for g in allgroups}):
  gs=[g for g in allgroups if g['kind']==kind]; centers=normalize(np.array([X[g['member_ids']].mean(0) for g in gs])); corpus=np.array([b['id'] for b in bs if b['kind']==kind and (view=='semantic' or b['id'] in p['density_islands']['fit_book_ids'])])
  for gi,g in enumerate(gs):
   old=g.get('name_embedding',{}).get('previous_name',g['name']); names=list(dict.fromkeys(base+[old])); rounds=[]
   def evaluate(names):
    V=embed(names);sims=V@centers.T; own=sims[:,gi]; other=np.max(np.delete(sims,gi,axis=1),axis=1) if len(gs)>1 else np.zeros(len(names)); margin=own-other
    # Prefer a name whose nearest centroid is its own, then reward exact-name
    # cosine alignment and contrast. No rating values enter the objective.
    score=own-.2*other; order=sorted(range(len(names)),key=lambda j:(margin[j]>0,float(score[j])),reverse=True)
    return V,sims,margin,score,order
   for iteration in range(3):
    V,sims,margin,score,order=evaluate(names);best=order[0]
    rounds.append(dict(round=iteration+1,candidate_count=len(names),best_name=names[best],cosine=float(sims[best,gi]),margin=float(margin[best]),score=float(score[best])))
    if iteration==2:break
    additions=[]
    for j in order[:8]:
     core=re.sub(r' (Island|Isles|Shores|Bay)$','',names[j]);parts=core.split(' and ')
     additions += [core+s for s in ['', ' Island',' Isles',' Shores',' Bay',' Coast',' Harbor']]
     if len(parts)>1: additions += [x.title()+s for x in parts for s in ['', ' Island',' Isles']]
     # Revise the best phrases with words extracted from actual member profiles.
     for term in g.get('word_group',[]):
      if term.lower() not in core.lower() and len(core.split())<=2 and ' and ' not in core.lower():
       term={'dragon':'Dragons','kingdom':'Kingdoms','relationship':'Relationships','planet':'Planets','detective':'Detectives','criminal':'Criminals','audience':'Performance','imaginative':'Imagination'}.get(term,term.title())
       additions += [core+' and '+term,core+' and '+term+' Island']
    names=list(dict.fromkeys(n for n in names+additions if len(n.split())<=5 and n.lower().count(' and ')<=1 and not re.search(r'\b(Island|Isles|Shores|Bay|Coast|Harbor)\b.+',n)))
   V,sims,margin,score,order=evaluate(names);j=order[0];name=names[j];v=V[j];near=corpus[np.argsort(-(X[corpus]@v))[:8]];oldv=embed([old])[0]
   evidence=dict(model='nomic-ai/nomic-embed-text-v1.5-Q',input_text='clustering: '+name,previous_name=old,cosine=float(sims[j,gi]),previous_cosine=float(oldv@centers[gi]),nearest_island_id=gs[int(np.argmax(sims[j]))]['id'],nearest_island_name=name if np.argmax(sims[j])==gi else gs[int(np.argmax(sims[j]))]['name'],own_centroid_rank=int(1+sum(sims[j]>sims[j,gi])),centroid_margin=float(margin[j]),nearest_book_ids=near.tolist(),nearest_books_in_island=int(sum(i in g['member_ids'] for i in near)),rounds=rounds,top_alternatives=[dict(name=names[k],cosine=float(sims[k,gi]),margin=float(margin[k])) for k in order[:5]])
   g.update(name=name,name_embedding=evidence)
   report.append(dict(view=view,id=g['id'],old=old,name=name,**{k:evidence[k] for k in ['cosine','previous_cosine','centroid_margin','own_centroid_rank','nearest_books_in_island']},rounds=rounds))
   print(view,old,'=>',name,round(evidence['previous_cosine'],3),'->',round(evidence['cosine'],3),'margin',round(float(margin[j]),3),'rank',evidence['own_centroid_rank'],flush=True)
method='Three rounds of exact-name embedding search in the same frozen Nomic space as the books. Each name is encoded with the same clustering prefix. Rank candidates by own-centroid cosine minus 0.2 times the strongest competing-centroid cosine, prioritizing names whose closest centroid is their own. Start with readable theme names, then revise the strongest candidates with geographic suffixes and member-derived words. Book positions, DBSCAN membership and ratings stay fixed.'
p['density_islands']['name_method']=method;p['islands']['name_method']=method
(ROOT/'dist/data/leandra.json').write_text(json.dumps(p,ensure_ascii=False,separators=(',',':')))
(OUT/'island_name_report.json').write_text(json.dumps(dict(method=method,results=report),ensure_ascii=False,indent=2))
np.savez_compressed(OUT/'island_name_vectors.npz',names=list(vectors),vectors=np.array(list(vectors.values())))

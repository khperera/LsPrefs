"""DBSCAN geography for the 250 references plus L's 74 books. No rating values used."""
import json
from pathlib import Path
import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[2];p=json.loads((ROOT/'dist/data/leandra.json').read_text());bs=p['books'];X=np.load(Path(__file__).parent/'nomic_original.npz')['vectors'];ii=np.array([b['id'] for b in bs if b['kind']=='Book' and (b.get('cohort') or b['status'] in ['Read','Wishlist'])]);old=[g for g in p['islands']['groups'] if g['kind']=='Book'];centers=normalize(np.array([X[g['member_ids']].mean(0) for g in old]));alltrials=[];views={}
with threadpool_limits(limits=2):
 for vi,view in enumerate(['gentle','tight','bold']):
  Z=np.array(p['island_maps']['plus250'][view])[ii];kd=NearestNeighbors(n_neighbors=5).fit(Z).kneighbors()[0][:,-1];best=None
  for ms in [2,3,4,5]:
   for q in [55,65,75,80,85,90,95]:
    eps=float(np.percentile(kd,q));db=DBSCAN(eps=eps,min_samples=ms).fit(Z);labels=db.labels_;keep=labels>=0;count=len(set(labels[keep]));coverage=keep.mean();largest=max([sum(labels==lab) for lab in set(labels[keep])] or [0])/len(ii)
    if count<2:continue
    sil=float(silhouette_score(Z[keep],labels[keep]));sem=float(silhouette_score(X[ii][keep],labels[keep],metric='cosine'));eligible=4<=count<=14 and coverage>=.9 and largest<=.35;score=sil+.15*coverage+.2*sem
    trial=dict(layout=view,eps=eps,min_samples=ms,neighbor_quantile=q,groups=count,coverage=float(coverage),noise=int(sum(~keep)),largest_fraction=float(largest),map_silhouette=sil,semantic_silhouette=sem,score=float(score),eligible=bool(eligible));alltrials.append(trial)
    if eligible and (best is None or score>best[0]):best=(score,labels,trial)
  assert best is not None,view
  _,labels,trial=best;groups=[]
  for lab in sorted(set(labels)-{-1}):
   jj=ii[labels==lab];center=normalize(X[jj].mean(0)[None])[0];match=int(np.argmax(centers@center));template=old[match];reps=jj[np.argsort(-(X[jj]@center))[:8]]
   g={k:v for k,v in template.items() if k in ['name','color','tagline','description']};g.update(id=1000+vi*100+int(lab),kind='Book',member_ids=jj.tolist(),representative_ids=reps.tolist(),semantic_template=template['id'])
   groups.append(g);print(view,g['id'],g['name'],len(jj),' | '.join(bs[i]['title'] for i in reps[:6]),flush=True)
  views[view]={'groups':groups,'parameters':trial,'noise_ids':ii[labels==-1].tolist()}
  print('SELECTED',view,trial,flush=True)
palette={'Misfit Mainland':'#a86885','Memoir Harbor':'#b38b31','Wonderwood Island':'#8166b4','Nightmare Atoll':'#3a8c85','Starbound Shores':'#587cc2','Love Sick Island':'#c66891','Murder Mystery Isles':'#477da4','Discovery Reef':'#758843','Blackmail Bay':'#778494','Fresh Start Cove':'#ac7c49','Memory Highlands':'#9a6ab3','True Story Coast':'#728c5e','Spyglass Strait':'#348ca5','Crosscurrents':'#a3876f','Timewarp Shoal':'#9d6659','Neon Shoal':'#6874b8'}
for view,data in views.items():
 for g in data['groups']:
  titles={bs[i]['title'] for i in g['member_ids']};n=len(titles)
  if titles=={'Dark Matter','Recursion'}:g.update(name='Timewarp Shoal',description='Alternate worlds, memory, and time create fast-moving puzzles about identity and reality.')
  elif titles=={'Neuromancer','The Peripheral'}:g.update(name='Neon Shoal',description='Networked technology, corporate power, and altered realities connect these cyberpunk stories.')
  elif g['semantic_template']==7 and 'My Friends' in titles and 'The Inheritance of Loss' not in titles and n<50:g.update(name='Fresh Start Cove',description='Friendships and family ties shape new beginnings. Young people and outsiders seek a place to belong while facing loss and social pressure.')
  elif g['semantic_template']==5 and 'Born a Crime' in titles:g.update(name='True Story Coast',description='Real lives, political power, and scientific discovery connect these accounts. Personal experiences meet larger systems and social change.')
  elif g['semantic_template']==7 and 'The Inheritance of Loss' in titles and 'My Friends' not in titles and n<50:g.update(name='Memory Highlands',description='People look back on family, war, class, and social change. Memory and divided loyalties connect these literary stories.')
  elif titles <= {'The Thirty-Nine Steps','The Bourne Identity','The Spy Who Came in from the Cold','The Day of the Jackal'}:g.update(name='Spyglass Strait',description='Agents, assassins, and fugitives cross borders while secrets put lives at risk. Suspicion and pursuit drive these spy thrillers.')
  elif n<8 and 'Frankenstein' in titles and "Carl's Doomsday Scenario" in titles:g.update(name='Crosscurrents',description='This small, mixed group crosses adventure, ambition, and survival in very different settings.')
  elif g['semantic_template']==8 and n>20:g.update(name='Murder Mystery Isles',description='Clues, hidden motives, and dangerous secrets connect mysteries and thrillers. Detectives, witnesses, and criminals offer competing accounts.')
  g['color']=palette.get(g['name'],g['color'])
p['density_islands']={'views':views,'fit_book_ids':ii.tolist(),'method':'DBSCAN on each displayed expanded UMAP map. Radius and min_samples selected using map silhouette and semantic coherence, with at least 90% coverage and no dominant cluster. Includes 250 added books plus 49 rated and 25 wishlist books. Ratings are excluded.'};(ROOT/'dist/data/leandra.json').write_text(json.dumps(p,ensure_ascii=False,separators=(',',':')));(Path(__file__).parent/'dbscan_trials.json').write_text(json.dumps(alltrials,indent=2))

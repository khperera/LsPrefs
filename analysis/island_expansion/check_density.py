import json
from pathlib import Path
import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import silhouette_score
p=json.load(open('dist/data/leandra.json'));bs=p['books'];ii=np.array([b['id'] for b in bs if b['kind']=='Book' and (b.get('cohort') or b['status'] in ['Read','Wishlist'])]);X=np.load('analysis/island_expansion/nomic_original.npz')['vectors'];assigned=set(i for g in p['islands']['groups'] for i in g['member_ids']);tour=[b for b in bs if b.get('cohort')];print('Current gray',sum(b['id'] not in assigned for b in tour),'/',len(tour),flush=True)
for view in ['gentle','tight','bold']:
 Z=np.array(p['island_maps']['plus250'][view])[ii];dist=NearestNeighbors(n_neighbors=5).fit(Z).kneighbors()[0][:,-1];rows=[]
 for ms in [3,4,5]:
  for quant in [55,65,75,80,85,90,95]:
   eps=float(np.percentile(dist,quant));cl=DBSCAN(eps=eps,min_samples=ms).fit(Z);lab=cl.labels_;keep=lab>=0;count=len(set(lab[keep]));sizes=sorted([int(sum(lab==k)) for k in set(lab[keep])],reverse=True)
   if count<2:continue
   rows.append(dict(view=view,min_samples=ms,q=quant,eps=eps,groups=count,noise=int(sum(~keep)),largest=sizes[0],silhouette=float(silhouette_score(Z[keep],lab[keep])),semantic_silhouette=float(silhouette_score(X[ii][keep],lab[keep],metric='cosine')),sizes=sizes))
 print(view,json.dumps(rows,indent=1),flush=True)
Path('analysis/island_expansion/dbscan_trials.json').write_text(json.dumps(rows,indent=2))

import json,warnings
from pathlib import Path
import numpy as np
from sklearn.decomposition import PCA
from sklearn.cluster import HDBSCAN
from sklearn.metrics import silhouette_score
from threadpoolctl import threadpool_limits
warnings.filterwarnings('ignore',category=FutureWarning)
ROOT=Path(__file__).resolve().parents[2];p=json.loads((ROOT/'dist/data/leandra.json').read_text());bs=p['books'];X=np.load(Path(__file__).parent/'nomic_original.npz')['vectors'];groups=[];reports={}
with threadpool_limits(limits=2):
 for kind in ['Book','Film / TV']:
  ids=np.array([b['id'] for b in bs if b['kind']==kind]);best=None
  for dim in [8,12,20]:
   Z=PCA(dim,random_state=42).fit_transform(X[ids])
   for size in [6,8,10]:
    for samples in [2,3,4]:
     for method in ['eom','leaf']:
      labels=HDBSCAN(min_cluster_size=size,min_samples=samples,cluster_selection_method=method).fit_predict(Z);keep=labels>=0;count=len(set(labels[keep]));coverage=keep.mean()
      if not 3<=count<=12 or coverage<.4:continue
      silhouette=float(silhouette_score(X[ids][keep],labels[keep],metric='cosine'));largest=max(np.bincount(labels[keep]))/keep.sum();score=silhouette+.12*coverage-.12*largest
      result=dict(dim=dim,min_cluster_size=size,min_samples=samples,selection=method,clusters=count,coverage=float(coverage),silhouette=silhouette,largest_fraction=float(largest),score=score)
      if best is None or score>best[0]:best=(score,labels,result)
  assert best is not None
  labels=best[1];reports[kind]=best[2]
  for lab in sorted(set(labels)-{-1}):
   jj=ids[labels==lab];center=X[jj].mean(0);center/=np.linalg.norm(center);reps=jj[np.argsort(-(X[jj]@center))[:6]];groups.append(dict(id=len(groups),kind=kind,member_ids=jj.tolist(),representative_ids=reps.tolist()))
  print(kind,reports[kind],[(int(lab),int(sum(labels==lab))) for lab in set(labels)],flush=True)
p['islands']={'groups':groups,'method':'HDBSCAN on label-free PCA embeddings, separately for books and screen. Parameters chosen by cosine silhouette, coverage and cluster balance, without personal ratings.','selection':reports};(ROOT/'dist/data/leandra.json').write_text(json.dumps(p,ensure_ascii=False,separators=(',',':')))

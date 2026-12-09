"""Check exact-name vectors and frozen island memberships against persisted evidence."""
import json
from pathlib import Path
import numpy as np
from sklearn.preprocessing import normalize
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).parent
p=json.loads((ROOT/'dist/data/leandra.json').read_text());X=normalize(np.load(OUT/'nomic_original.npz')['vectors']);cache=np.load(OUT/'island_name_vectors.npz');lookup=dict(zip(cache['names'],cache['vectors']));allsets=[('semantic',p['islands']['groups'])]+[(v,d['groups']) for v,d in p['density_islands']['views'].items()]
count=0
for view,groups in allsets:
 for kind in {g['kind'] for g in groups}:
  gs=[g for g in groups if g['kind']==kind];C=normalize(np.array([X[g['member_ids']].mean(0) for g in gs]))
  for i,g in enumerate(gs):
   e=g['name_embedding'];v=lookup[g['name']];sims=C@v
   assert e['input_text']=='clustering: '+g['name']
   assert np.isclose(sims[i],e['cosine'],atol=1e-6)
   assert np.argmax(sims)==i==next(k for k,h in enumerate(gs) if h['id']==e['nearest_island_id'])
   assert e['own_centroid_rank']==1
   assert e['cosine']>=e['previous_cosine']
   assert len(e['rounds'])==3
   assert len(g['name'].split())<=5
   assert all(r['candidate_count']<=e['rounds'][-1]['candidate_count'] for r in e['rounds'])
   count+=1
print(f'PASS: {count} exact displayed names reproduce their recorded cosine; each is nearest its own island and improves on the previous name.')

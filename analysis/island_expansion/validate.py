import json,re
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];p=json.loads((ROOT/'dist/data/leandra.json').read_text());old=json.loads((Path(__file__).parent/'baseline.json').read_text());bs=p['books']
assert len(bs)==664
assert len([b for b in bs if b['kind']=='Book'])==374
assert len([b for b in bs if b['status']=='Candidate'])==300
assert len([b for b in bs if b.get('cohort')=='Genre tour 200'])==200
assert len([b for b in bs if b.get('cohort')=='Genre tour 50'])==50
assert [b['rating'] for b in bs[:414]]==[b['rating'] for b in old['books']]
assert next(b['rating'] for b in bs if b['title']=='All Systems Red')==3
assert all(b['rating'] is None for b in bs[414:])
assert len({re.sub('[^a-z0-9]','',b['title'].lower()) for b in bs if b['kind']=='Book'})==374
spaces=set(bs[0]['spaces']);assert len(spaces)==17
for b in bs:
 assert set(b['spaces'])==spaces
 for space in spaces:
  assert np.isfinite([b['spaces'][space][k] for k in ['pca','tsne']]).all()
  assert len(b['neighbors_by_space'][space])>=4
for pool in p['island_maps'].values():
 for coords in pool.values():assert np.array(coords).shape==(664,2) and np.isfinite(coords).all()
for q in p['queries']:
 for space in spaces:
  assert all(str(b['id']) in q['spaces'][space]['distances'] for b in bs if b['status']=='Candidate')
assert len(p['rating_head']['candidate_scores'])==664
for b in bs:
 if b['kind']=='Book':assert p['rating_head']['candidate_scores'][b['id']] is not None
for f in Path(__file__).parent.glob('*.npz'):
 space=f.stem;orig=np.load(ROOT/f'analysis/embeddings_{space}.npz')['vectors'];new=np.load(f)['vectors'];assert np.array_equal(orig,new[:414]),space
for g in p['islands']['groups']:assert g['name'] and g['vector_keywords']
print('PASS: 664 stories; 374 books; 300 candidates; all original ratings/vectors preserved; 17 finite maps; all rankings and island maps complete.')

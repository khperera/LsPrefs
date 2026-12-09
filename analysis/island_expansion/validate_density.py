"""Check stored density membership and that the reference pool covers L's collection."""
import json
from pathlib import Path
import numpy as np
from sklearn.cluster import DBSCAN
ROOT=Path(__file__).resolve().parents[2];p=json.loads((ROOT/'dist/data/leandra.json').read_text());bs=p['books'];d=p['density_islands'];ids=np.array(d['fit_book_ids']);assert len(ids)==324
assert sum(bs[i]['status']=='Read' for i in ids)==49
assert sum(bs[i]['status']=='Wishlist' for i in ids)==25
assert sum(bool(bs[i].get('cohort')) for i in ids)==250
for layout,view in d['views'].items():
 Z=np.array(p['island_maps']['plus250'][layout])[ids];c=view['parameters'];lab=DBSCAN(eps=c['eps'],min_samples=c['min_samples']).fit_predict(Z)
 assert set(ids[lab==-1])==set(view['noise_ids'])
 actual={frozenset(ids[lab==v]) for v in set(lab)-{-1}}
 stored={frozenset(g['member_ids']) for g in view['groups']};assert actual==stored
 assert len(stored)==c['groups']
 for g in view['groups']:
  assert g['name'] and g['description'] and g['word_group']
  assert set(g['representative_ids'])<=set(g['member_ids'])
  assert all(1<=w['book_count']<=w['member_count']==len(g['member_ids']) for w in g['word_evidence'])
  assert set(g['word_group'])<=set(w['phrase'] for w in g['word_evidence'])
assert len(d['views']['tight']['noise_ids'])==5
assert sum(bool(bs[i].get('cohort')) for i in d['views']['tight']['noise_ids'])==2
print('PASS: DBSCAN memberships reproduce for all three layouts; 250 reference + 49 read + 25 wishlist; island words and representatives match memberships.')

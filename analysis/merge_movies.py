"""Normalize independently extracted screenshot batches and expose conflicts."""
import json,re,unicodedata
from pathlib import Path
import pandas as pd
from fastembed import TextEmbedding
import numpy as np

root=Path(__file__).resolve().parent
files=['movies_old.csv','movies_new.csv','movies_classics.csv','movies_middle_a.csv','movies_middle_b.csv','movies_middle_c.csv']
rows=[]
for filename in files:
    data=pd.read_csv(root/filename).fillna('')
    for row in data.to_dict('records'):
        title=str(row['title']).strip()
        year=row.get('year',row.get('release_year',''))
        if year!='':
            try:year=int(float(year))
            except ValueError:year=''
        source=row.get('source',row.get('source_files',row.get('source_filenames','')))
        source=','.join(re.findall(r'80\d{2}',str(source)))
        description=str(row.get('description','')).strip()
        if any(s in description.lower() for s in ['the screenshot shows','the poster identifies','plot cannot','not verified','the poster presents','title is visible on the poster']):description=''
        key=unicodedata.normalize('NFKD',title).encode('ascii','ignore').decode().lower()
        key=re.sub(r'[^a-z0-9]+','',key)
        aliases={'fallguy':'thefallguy','fearstreet1994':'fearstreetpartone1994','fearstreet1978':'fearstreetparttwo1978'}
        key=aliases.get(key,key)
        # Different films sharing a title remain separate when year metadata exists.
        if key in ['meangirls','residentevil'] and year!='':key+=str(year)
        rating=pd.to_numeric(row.get('rating',''),errors='coerce')
        rows.append(dict(key=key,title=title,year=year,rating=rating,source=source,genre=str(row.get('genre','')),description=description,notes=str(row.get('notes','')),extraction_file=filename))
merged=[];conflicts=[]
for key,group in pd.DataFrame(rows).groupby('key',sort=False):
    entries=group.to_dict('records')
    scores=sorted(set(group.rating.dropna().tolist()))
    best=max(entries,key=lambda x:len(x['description']))
    result=best.copy()
    result['source']=','.join(sorted(set(s for e in entries for s in e['source'].split(',') if s)))
    result['notes']='; '.join(dict.fromkeys(e['notes'] for e in entries if e['notes']))
    result['extraction_file']=','.join(dict.fromkeys(e['extraction_file'] for e in entries))
    if len(scores)>1:
        conflicts.append(dict(title=best['title'],entries=[{k:e[k] for k in ['rating','source','extraction_file']} for e in entries]))
        result['rating']=np.nan
        result['notes']+='; conflicting screenshot transcriptions; excluded from fitting until reviewed'
    elif scores:result['rating']=scores[0]
    else:result['rating']=np.nan
    merged.append(result)
catalog=pd.DataFrame(merged)
catalog.to_csv(root/'movies_catalog.csv',index=False)
usable=catalog[catalog.description.str.len().ge(50)].copy().reset_index(drop=True)
usable.to_csv(root/'movies_merged.csv',index=False)
(root/'movie_extraction_conflicts.json').write_text(json.dumps(conflicts,indent=2))
print('Catalog',len(catalog),'with usable descriptions',len(usable),'rated',usable.rating.notna().sum(),'conflicts',len(conflicts),flush=True)
print(json.dumps(conflicts,indent=2),flush=True)
texts=(usable.genre+'. '+usable.description).tolist()
model=TextEmbedding(model_name='sentence-transformers/all-MiniLM-L6-v2',cache_dir=str(root/'model_cache'),threads=2)
vectors=np.array(list(model.embed(texts,batch_size=32)))
vectors/=np.linalg.norm(vectors,axis=1,keepdims=True)
np.save(root/'movie_embeddings.npy',vectors)
print('Embedded movie/TV descriptions',vectors.shape,flush=True)

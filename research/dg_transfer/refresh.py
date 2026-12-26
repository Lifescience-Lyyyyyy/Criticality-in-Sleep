"""Search the current public archive for staged and hippocampal alternatives."""
from survey import get
from segments import read
from urllib.parse import quote
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import re,json
api='https://api.dandiarchive.org/api/dandisets/'
sources={}
queries={}
for term in ['sleep','hippocamp','dentate','NREM','slow wave','CA3','hippocampus cortex']:
    hits=[]
    url=api+'?page_size=100&search='+quote(term)
    while url:
        q=get(url)
        for a in q['results']:
            v=a['most_recent_published_version'] or a['draft_version']
            sources[a['identifier']]=dict(ds=a['identifier'],version=v['version'],name=v['name'])
            hits.append(a['identifier'])
        url=q["next"]
    queries[term]=hits
    print(term,len(hits))
def check(row):
    meta=get(api+row['ds']+'/versions/'+row['version']+'/')
    tags=[]
    for name,expr in [('state',r'\b(?:sleep\w*|rem|sws|nrem|non.rem|slow.wave)'),('hipp',r'hippocamp|\bca[13]\b|dentate|\bDG\b'),('dg',r'\bdg\b|dentate|granule cell'),('ctx',r'cort[eix]|neocort|\brsc\b|\bm?pfc\b|\beeg\b')]:
        if re.search(expr,row['name']+' '+meta.get('description',''),re.I):tags.append(name)
    return dict(row,tags=tags,assets=meta.get('assetsSummary',{}).get('numberOfFiles'))
with ThreadPoolExecutor(4) as p:
    rows=list(p.map(check,sources.values()))
print('total',len(rows))
for a in rows:
    if 'hipp' in a['tags'] and ('state' in a['tags'] or 'dg' in a['tags']):
        print(a['ds'],a['tags'],a['name'][:60])
Path('search.json').write_text(json.dumps(dict(queries=queries,rows=rows),indent=1)+'\n')

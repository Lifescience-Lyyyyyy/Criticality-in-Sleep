"""Survey the public DANDI index by title, keeping candidate records and stable identifiers."""
from survey import get
import json,re
url="https://api.dandiarchive.org/api/dandisets/?page_size=100&ordering=identifier"
candidates=[]
total=0
while url:
    res=get(url)
    for x in res["results"]:
        v=x["most_recent_published_version"] or x["draft_version"]
        total+=1
        if re.search("sleep|dentate|hippocamp|neuro[pP]ixel|brain.wide|slow.wave|entorhinal|sharp.wave|ripple|neocorti|non.rem|CA3|multi.area|granule cell",v["name"],re.I):
            candidates.append(dict(id=x["identifier"],version=v["version"],name=v["name"]))
    url=res["next"]
print(total,len(candidates))
json.dump(dict(screened=total,candidates=candidates),open("catalog.json","w"),indent=1)
for r in candidates:
    if re.search("sleep|dentate|CA3|entorhinal",r["name"],re.I):
        print(r["id"],r["name"][:76])

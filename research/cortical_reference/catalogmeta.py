"""Cross-check descriptions, including DANDI search results not retrieved by title."""
from survey import get
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json,re,urllib.parse
base="https://api.dandiarchive.org/api/dandisets/"
rows={r["id"]:r for r in json.load(open("catalog.json"))["candidates"]}
hits={}
for term in ("sleep","dentate","NREM","hippocampus cortex"):
    url=base+"?page_size=100&search="+urllib.parse.quote(term)
    hits[term]=[]
    while url:
        q=get(url)
        for x in q["results"]:
            v=x["most_recent_published_version"] or x["draft_version"]
            hits[term].append(x["identifier"])
            rows[x["identifier"]]=dict(id=x["identifier"],version=v["version"],name=v["name"])
        url=q["next"]
    print(term,len(hits[term]))
def details(row):
    ds=row["id"]
    d=get(base+ds+"/versions/"+row["version"]+"/")
    s=d.get("description","")
    return dict(row,nwb=d.get("assetsSummary",{}).get("numberOfFiles"),tags=sorted(set(re.findall(r"\b(?:ca[13]|dg|dentate|entorhinal|granule|hippocamp\w*|cort\w*|neocort\w*|rsc|mpfc|lfp|sleep\w*|rem|nrem|sws|eeg|spik\w*)\b",s.lower()))),length=len(s))
with ThreadPoolExecutor(4) as pool:
    records=list(pool.map(details,rows.values()))
Path("descriptions.json").write_text(json.dumps(dict(search=hits,records=records),indent=1))
for r in records:
    if {"sleep","nrem","sws","dg","dentate"}.intersection(r["tags"]) or r["id"] in ("000638","001704","000165","001695"):
        print(r["id"],r["name"][:41]," ".join(r["tags"])[:109])

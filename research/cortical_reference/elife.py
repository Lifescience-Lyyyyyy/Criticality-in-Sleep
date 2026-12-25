"""Check the contents of the published source table, not the article's example panels."""
import requests,zipfile,hashlib,json,io,openpyxl
from pathlib import Path
url="https://pmc-oa-opendata.s3.amazonaws.com/PMC11968106.1/elife-100196-data1.xlsx"
r=requests.get(url,timeout=65)
r.raise_for_status()
data=r.content
wb=openpyxl.load_workbook(io.BytesIO(data),read_only=True,data_only=True)
rows={}
for s in wb:
    rows[s.title]=dict(shape=[s.max_row,s.max_column],head=[[v[:75] for v in t if isinstance(v,str)] for t in s.iter_rows(max_row=3,max_col=6,values_only=True)])
print([(k,v["shape"]) for k,v in rows.items()][:33])
Path("elife.json").write_text(json.dumps(dict(url=url,sha256=hashlib.sha256(data).hexdigest(),tabs=rows),indent=1))

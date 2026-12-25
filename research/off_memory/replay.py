"""Replay previously pinned DANDI windows through the existing Colab NWB reader."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import gzip
import json
from pathlib import Path
from zipfile import ZipFile
from hashlib import sha256

from colab_extract import fetch


if __name__=="__main__":
    work=defaultdict(list)
    for data in ("phase8","posub"):
        rows=json.load(gzip.open(data+"-unit-windows-receipt.json.gz"))["verified"]
        for r in rows:
            # The two source archives each start at index zero.
            work[r["meta"]["asset_id"]].append(dict(r,index=r["index"]+(1000 if data=="posub" else 0)))
    passed=[]
    failed=[]
    with ThreadPoolExecutor(4) as pool:
        futures={pool.submit(fetch,v):k for k,v in work.items()}
        for future in as_completed(futures):
            key=futures[future]
            try:
                found=future.result()
                for r,old in zip(found,work[key],strict=True):
                    assert r["matrix_sha256"]==old["matrix_sha256"],(r["index"],"matrix hash")
                passed.extend(found)
            except Exception as error:
                failed.append([key,type(error).__name__,str(error).split("?")[0][:100]])
                print("FAILED",*failed[-1],flush=True)
    passed.sort(key=lambda x:x["index"])
    with ZipFile("verified.zip","w") as z:
        z.writestr("receipt.json",json.dumps(dict(verified=passed,unavailable=failed)))
        for row in passed:
            z.write(str(row["index"])+".npz")
    print(len(passed),len(failed),sha256(Path("verified.zip").read_bytes()).hexdigest())

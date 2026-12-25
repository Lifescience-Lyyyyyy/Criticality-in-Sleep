"""Diagnostic of first-date training moments, without using any fitted distances."""
from triad import train, AREAS, STATES
import numpy as np
import json
import pandas as pd

data,_=train(json.load(open("sessions.json")))
rows=[]
for s in STATES:
    for a in AREAS:
        values=np.mean([x for (m,b,t),x in data.items() if b==a and t==s],axis=0)
        print(s,a,"0..10, 16, 32, 64 in units of 1/1000")
        for k,v in zip(("private","pair","cross"),values):
            print(k,np.round(v[list(range(11))+[16,32,64]]*1000,2))
            for i,x in enumerate(v):
                rows.append(dict(area=a,state=s,lag=i,component=k,value=x))
pd.DataFrame(rows).to_csv("training.csv",index=False)

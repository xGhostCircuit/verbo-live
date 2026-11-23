import json,sys,time,datetime as D
from pathlib import Path
f=lambda t:D.datetime.fromtimestamp(t).strftime('%H:%M:%S'); W=float(sys.argv[3]) if len(sys.argv)>3 else 60; t0=time.time()-W
ev=[json.loads(l) for l in open(sys.argv[1])]
for k in('heard','text'):
  out='';last=None
  for e in ev:
    if e['kind']!=k or e['t']<t0: continue
    if last is None or e['t']-last>2: out+=f'\n[{f(e["t"])}] '
    out+=e['delta'];last=e['t']
  print('==',k,out[-1200:])
rows=[l.split(',') for l in open(sys.argv[2]) if l.strip()]; rows=[r for r in rows if float(r[0])>t0]
lags=[float(r[6]) for r in rows if r[6]]; gaps=[round(float(r[5]),1) for r in rows if 1<float(r[5])<15]
print(f'PHONE last {W:.0f}s: {len(rows)} clips, lag avg {sum(lags)/max(1,len(lags)):.1f}s worst {max(lags or [0]):.1f}s, cut-outs {len(gaps)} {gaps}')

HYPOTHESIS: The target gripper ramps about 3x slower. In the original policy the closing fingers read as "stopped", so it lifts early; when the grasp does succeed, the longer closing time lets the hand descend further and grip near the carton centre. Those centre grips then give a prolonged lift during carry and a late release.

Run 44 shows the seed 4 target hand descending 4 cm during the 12-step slow closure (eef z 0.949 → 0.907) versus 1.5 cm in training. The grip ended 2.4 cm above the carton centre instead of 6.6 cm. The finger closing rate there is -0.044 m/s width versus -0.088 to -0.128 in training, consistent with the slower ramp. This raises a concern about Fix A. It makes slow closure read as training-speed closure, so "descend while closing" lasts the whole roughly 20-step closure. That may produce even lower grips.

To judge whether low grips are actually harmful, I will use the 100 training episodes. For each I will tabulate the grip offset (eef z − carton z at lift/carry onset) against success, release-onset joint-1 velocity, and landing x. If low grips also fail or release late in training, the descent during closing must be limited. If they succeed normally, seeds 4 and 17 are just unlucky, and the grip height is not the issue.

```python
def grip_stats(d, e):
    o=d['obs'][e]; ph=d['phases'][e]; pf=d['phase_first_step'][e]
    g=pf[1]
    if g<0: return None
    # offset at lift onset (or grasp+15)
    t = pf[2] if pf[2]>=0 else min(g+15,499)
    off = o[t,51]-o[t,9]
    r = release_info(d,e)
    rel = r[1] if (r is not None and len(r)>1) else None
    j1 = o[rel,36] if rel is not None else np.nan
    lag = (rel - r[0]) if rel is not None else None
    land = r[4] if (r is not None and len(r)>4) else None
    return dict(off=round(float(off),3), succ=bool(d['success'][e]), lift=pf[2], carry=pf[3], rel_lag=lag, j1=round(float(j1),2) if not np.isnan(j1) else None,
                landx=(None if land is None else float(land[0])), maxz=round(float(o[g:,9].max()),3))
S=[]
for s in range(100):
    gs=grip_stats(tr,s)
    if gs: gs['seed']=s; S.append(gs)
df=pd.DataFrame(S)
df['offbin']=pd.cut(df.off,[-0.1,0.03,0.045,0.055,0.065,0.2])
print(df.groupby('offbin').agg(n=('succ','size'),succ=('succ','mean'),rel_lag=('rel_lag','median'),j1=('j1','median'),landx=('landx','median'),maxz=('maxz','median')))
print(df.sort_values('off').head(12).to_string())
T=[]
for e,s in enumerate(seeds_tg):
    gs=grip_stats(tg,e)
    if gs: gs['seed']=s; T.append(gs)
print(pd.DataFrame(T).to_string())
```
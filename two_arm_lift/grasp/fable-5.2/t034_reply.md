HYPOTHESIS: The policy uses robot0's finger velocity as its "fingers still travelling" signal, which keeps the hand in its approach motion during closing and releases the lift when the fingers stop; in the target environment robot0's gripper slews at half rate, so this signal is half as strong, the hand starts lifting before the fingers have clamped handle0, and the grasp is missed or misplaced.

The recorded training commands agree with the synthetic ones in kind: while the fingers travel, robot0's hand is commanded about -16 to -24 mm/step sideways and -17 down, and actually moves about -1.3 and -1 to -2.5 mm/step; over a training closing this is the last 10 mm sideways and 15 mm down of the approach. With the gate restored, target closing lasts about twice as long, so the hand may travel roughly 10 mm further sideways and 10-15 mm lower than in training before the fingers stop, unless contact stops it. Whether that matters depends on how tolerant the grasp is to the hand's offset from the handle. I will measure, over the training episodes, the distribution of the handle offset (in the pot's own frame, so along and across the handle) at the moment a two-pad grasp is established, and the success rate as a function of the vertical offset. A wide working range would mean the extra travel is harmless; a narrow one would call for an additional measure.

```python
def yaw_from_quat(q):
    r=R.from_quat(q); return r.as_euler('zyx')[...,0]
rows=[]
for e in range(100):
    g=ph_tr[e,:,2]
    f=full0_tr[e]
    if f<=0 or f>150: continue
    # first step >= f-2 where grasp0 holds for 3 consecutive steps
    tg_=None
    for t in range(max(f-3,0), min(f+40,497)):
        if g[t] and g[t+1] and g[t+2]: tg_=t; break
    if tg_ is None: 
        rows.append(dict(ep=e,succ=int(tr['success'][e]),grasp=False)); continue
    o=obs_tr[e,tg_+1]; d=o[13:16]*1000
    yaw=yaw_from_quat(o[3:7]); c,s=np.cos(-yaw),np.sin(-yaw)
    dl=np.array([c*d[0]-s*d[1], s*d[0]+c*d[1], d[2]])   # offset in pot frame
    rows.append(dict(ep=e,succ=int(tr['success'][e]),grasp=True,t=tg_,dx=d[0],dy=d[1],dz=d[2],lx=dl[0],ly=dl[1],yaw=np.degrees(yaw),hold=ph_tr[e,tg_:tg_+100,2].mean(),gap=(o[65]-o[66])*1000))
dg=pd.DataFrame(rows); g=dg[dg.grasp]
print('n grasp',len(g),'of',len(dg))
print(g[['dx','dy','dz','lx','ly','yaw','gap','hold']].describe().round(1).loc[['mean','std','min','25%','50%','75%','max']].to_string())
g=g.copy(); g['dzbin']=pd.cut(g.dz,[-30,-5,0,5,10,15,40])
print(g.groupby('dzbin',observed=True).agg(n=('succ','size'),succ=('succ','mean'),hold=('hold','mean'),gap=('gap','mean')).round(2))
g['lxbin']=pd.cut(g.lx,[-80,-20,0,20,40,80]); print(g.groupby('lxbin',observed=True).agg(n=('succ','size'),succ=('succ','mean'),hold=('hold','mean')).round(2))
print('pot yaw at start: min/max deg', np.degrees(yaw_from_quat(obs_tr[:,0,3:7])).min().round(1), np.degrees(yaw_from_quat(obs_tr[:,0,3:7])).max().round(1))
```
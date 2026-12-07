HYPOTHESIS: the largest share of bad training outcomes comes from grasps that settle with the cube far off-centre along the pad width (hold-phase g2c x below -18 mm), and the policy's x set point depends on cube yaw, so a yaw-dependent offset is the underlying learned bias that the heavier target cube exposes.

Hold-phase x below -18 mm contains 15 episodes and about 7 of the 16 bad outcomes, with a 100% drop rate below -24 mm. The network is distributed (no dedicated close units, no dead units), so any hand-built circuit would be invasive, while an input-reading correction is cleaner if the offset has a systematic cause. I'll check whether the hold-phase g2c x offset is a function of cube yaw (mod 90 degrees) and cube position, and how the offset relates to bad outcomes jointly with grasp height.

```python
def yaw_mod90(q):
    y = np.degrees(yaw(q)); return (y+45)%90-45   # in [-45,45)
rows=[]
for e in range(100):
    s=tr['is_success'][e].astype(int)
    o=tr['obs'][e]
    t0=60; 
    yw=yaw_mod90(o[t0,3:7])
    if s.any():
        tl=int(np.argmax(s)); t=min(tl+30,499)
        rows.append(dict(ep=e,yaw=yw,cx=o[t0,0]*1000,cy=o[t0,1]*1000,x=o[t,7]*1000,y=o[t,8]*1000,z=o[t,9]*1000,bad=int(C.bad[e])))
Y=pd.DataFrame(rows)
print('corr hold x vs yaw: %.2f, vs cube x: %.2f, vs cube y: %.2f'%(np.corrcoef(Y.x,Y.yaw)[0,1], np.corrcoef(Y.x,Y.cx)[0,1], np.corrcoef(Y.x,Y.cy)[0,1]))
Y['yawbin']=pd.cut(Y.yaw,[-46,-30,-15,0,15,30,46])
g=Y.groupby('yawbin',observed=True); out=g[['x','y','z','bad']].mean().round(1); out['n']=g.size(); print(out)
print('hold x std within yawbins', g.x.std().round(1).values)
# 2D: bad vs (x<-18, z<-6)
Y['xl']=Y.x<-18; Y['zl']=Y.z<-6
g2=Y.groupby(['xl','zl']); t2=g2['bad'].mean().round(2).to_frame('bad_rate'); t2['n']=g2.size(); print(t2)
# cube position effect on hold x: cube x bins
Y['cxbin']=pd.cut(Y.cx,[-40,-15,-5,5,15,40]); g3=Y.groupby('cxbin',observed=True); o3=g3[['x','z','bad']].mean().round(1); o3['n']=g3.size(); print(o3)
```
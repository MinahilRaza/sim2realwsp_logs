HYPOTHESIS: The target carton is shorter but not narrower, so the policy's timed, height-blind finger closing narrows the fingers to the carton's width before the pads are below its lowered top edge; the fix must block that narrowing without stopping the finger motion that drives the dive.

The sharpened interlock (d0 = 0.014, 35 mm, a = 3) behaves as hoped. On the 100 short-carton approaches the modelled half-gap never drops below 32.3 mm while the site crosses the top, whereas the original goes below 30 mm in 87% of them (median 25.7 mm). No approach narrows to 28 mm shallower than 2.5 cm, aborts stay at 2%, and lifted-hold flips are gone (0.0%).

The one number still chosen partly by feel is the 35 mm width, so I want a geometric check of how much clearance is needed. I will fit the stable-grasp half-gap against the carton's yaw relative to the finger axis (a square cross-section should give half-gap ≈ k·(|cos θ| + |sin θ|) + b), and then compute for every recorded approach the half-gap required to clear the carton at the moment the site crosses the top level: the carton's half-extent along the finger axis plus the hand's sideways offset. If that requirement is below about 32 mm in nearly all approaches, the 35 mm threshold (dither floor 32.3 mm) is justified by geometry; if a sizeable share needs more, I will reconsider.

```python
def rel_yaw_and_side(o):
    """angle between the gripper finger axis (y, horizontal part) and the carton x axis, and offsets of carton centre from grip site along finger axis / approach-forward axis"""
    Re=quat_to_R(o[:,52:56]); Rm=quat_to_R(o[:,10:14])
    l=Re[:,:,1].copy(); l[:,2]=0; l/=np.linalg.norm(l,axis=1,keepdims=True)
    mx=Rm[:,:,0].copy(); mx[:,2]=0; mx/=np.linalg.norm(mx,axis=1,keepdims=True)
    cth=np.abs((l*mx).sum(1)); sth=np.sqrt(np.clip(1-cth**2,0,1))
    dvec=o[:,7:10]-o[:,49:52]; side=(dvec*l).sum(1)
    return cth+sth, side, np.abs(Re[:,2,1])
rows=[]
for d,nm_d in ((tr,'tr'),(tg,'tg')):
    for e in range(d['obs'].shape[0]):
        o=d['obs'][e].astype(np.float64); g=np.roll(d['phases'][e][:,1],1)&np.roll(d['phases'][e][:,2],1)
        if g.sum()>5:
            ext,side,_=rel_yaw_and_side(o[g]); f=0.5*(o[g,60]-o[g,61])*1000; rows.append((nm_d,e,np.median(ext),np.median(f)))
G=pd.DataFrame(rows,columns=['env','ep','ext','f_lift'])
for nm_d in ('tr','tg'):
    s=G[G.env==nm_d]; A=np.stack([s.ext.values,np.ones(len(s))],1); co=np.linalg.lstsq(A,s.f_lift.values,rcond=None)[0]
    print('%s: grasp half-gap = %.1f mm * (|cos|+|sin|) + %.1f mm   (n=%d, corr %.2f, rms resid %.2f mm) | at aligned (1.0): %.1f, diagonal (1.414): %.1f'%(nm_d,co[0],co[1],len(s),np.corrcoef(s.ext,s.f_lift)[0,1],(A@co-s.f_lift.values).std(),co[0]+co[1],1.414*co[0]+co[1]))
Aall=np.stack([G.ext.values,np.ones(len(G))],1); kb=np.linalg.lstsq(Aall,G.f_lift.values,rcond=None)[0]; print('pooled k, b:',np.round(kb,2))
# required half-gap to clear the carton when the site crosses the top level (recorded approaches, original policy)
def crossing(d,name,levels=(-1.0,0.0,1.0)):
    out={lv:[] for lv in levels}
    for e in range(d['obs'].shape[0]):
        o=d['obs'][e].astype(np.float64); fm=first_move(d,e); top=Z_FLOOR+TOP_RATIO*(o[5,9]-Z_FLOOR); dep=(top-o[:,51])*100
        for lv in levels:
            k=np.where(dep[20:fm]>=lv)[0]
            if not len(k): continue
            t=20+int(k[0]); ext,side,roll=rel_yaw_and_side(o[t:t+1]); f=0.5*(o[t,60]-o[t,61])*1000
            out[lv].append((kb[0]*ext[0]+kb[1],abs(side[0])*1000,f,roll[0],bool(d['success'][e])))
    for lv in levels:
        a=np.array(out[lv],dtype=float); req=a[:,0]+a[:,1]
        print('%s site %+.0f cm rel. top (n=%d): carton half-extent along fingers med %.1f max %.1f | |side offset| mm med %.1f p90 %.1f max %.1f | required half-gap: med %.1f p90 %.1f p95 %.1f max %.1f | frac > 32.3: %.2f | recorded half-gap med %.1f; frac recorded < required: %.2f'%(
            name,lv,len(a),np.median(a[:,0]),a[:,0].max(),np.median(a[:,1]),np.percentile(a[:,1],90),a[:,1].max(),np.median(req),np.percentile(req,90),np.percentile(req,95),req.max(),(req>32.3).mean(),np.median(a[:,2]),(a[:,2]<req).mean()))
    return out
cr_tg=crossing(tg,'TARGET'); cr_tr=crossing(tr,'TRAIN ')
a=np.array(cr_tg[0.0],dtype=float); req=a[:,0]+a[:,1]
print('target, at top crossing: recorded half-gap minus required (mm) | failures:',np.round((a[:,2]-req)[a[:,4]==0],1),'| successes:',np.round((a[:,2]-req)[a[:,4]==1],1))
```
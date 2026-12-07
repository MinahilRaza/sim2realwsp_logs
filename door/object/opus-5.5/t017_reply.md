HYPOTHESIS: Lower friction at the gripper–handle contact in the target. The fingers slide along or off the 12.6 cm lever while pressing it down, so the handle stalls around 1 rad and the grip is lost before the door is pulled.

The handle site sits at the lever tip. The lever has radius 0.126 m about a pivot axis normal to the door face; at q = 0 it points horizontally away from the hinge, and turning moves the tip downward. To test the slip hypothesis directly, I'll express the eef in a lever-fixed frame for every step of turning, using a per-episode circle fit while the hinge is small. The three coordinates are: radial position along the lever from the pivot, tangential offset (positive = on the side the tip moves toward, i.e. above or below the lever), and axial offset from the door. I'll compare these between environments in handle-angle bins. If the target eef drifts radially toward the tip, or off the pressing side, as the angle grows (while training stays put), that is direct evidence of slipping.

```python
def lever_frame(O, e):
    Oe=O[e]; m=(Oe[:,6]<0.03)&(Oe[:,13]>0.05)
    if m.sum()<10: return None
    P=Oe[m,3:6]-Oe[m,0:3]; c0=P.mean(0); U,S,Vt=np.linalg.svd(P-c0); nrm=Vt[2]
    if nrm[1]<0: nrm=-nrm
    e1,e2=Vt[0],Vt[1]; xy=np.stack([(P-c0)@e1,(P-c0)@e2],1)
    sol=np.linalg.lstsq(np.c_[2*xy,np.ones(len(xy))],(xy**2).sum(1),rcond=None)[0]
    pivot_rel=c0+sol[0]*e1+sol[1]*e2
    return pivot_rel, nrm, np.sqrt(sol[2]+sol[:2]@sol[:2])
def eef_in_lever(O,e):
    lf=lever_frame(O,e)
    if lf is None: return None
    pr,n,r=lf
    piv=O[e,:,0:3]+pr; hp=O[e,:,3:6]; eef=O[e,:,49:52]
    u=hp-piv; u/=np.linalg.norm(u,axis=1,keepdims=True)
    t=np.cross(n,u)
    # orient t so that it points toward tip motion direction for increasing q: tip goes down at q=0 => t_z<0 at q~0
    sgn=-np.sign(np.cross(n,np.array([-1,0,0]))[2]) if False else 1
    v=eef-piv
    return np.stack([np.sum(v*u,1), np.sum(v*t,1), v@n],1), r, t
# determine orientation of t: check t z-component at small q
res=eef_in_lever(O_tr,0); print('t at t=30', res[2][30].round(3), 'r',round(res[1],4))
for name,O in [('tr',O_tr[:20]),('tg',O_tg)]:
    acc={lo:[] for lo in [0.0,0.3,0.6,0.9,1.2]}
    for e in range(20):
        r_=eef_in_lever(O,e)
        if r_ is None: continue
        L=r_[0]; d=np.linalg.norm(O[e,:,10:13],axis=1)
        for lo in acc:
            mm=(O[e,:,13]>=lo)&(O[e,:,13]<lo+0.3)&(O[e,:,6]<0.05)
            if mm.any(): acc[lo].append(np.r_[L[mm].mean(0), d[mm].mean(), O[e,mm,60].mean()])
    for lo,v in acc.items():
        v=np.array(v); print(name,'hq bin',lo,'n_ep',len(v),'radial/tang/axial (cm)',(v[:,:3].mean(0)*100).round(2),'sd',(v[:,:3].std(0)*100).round(2),'d',v[:,3].mean().round(3),'finger',v[:,4].mean().round(4))
```
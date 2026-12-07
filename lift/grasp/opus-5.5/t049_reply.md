HYPOTHESIS: The target cube is about 3x heavier. Held cubes slip out suddenly at full grip force, probably by pivoting about the finger-contact axis when the grasp is off-centre (gravity torque about 3x larger, torsional pad friction unchanged), rather than through grip relaxation or arm sag.

The gripper-relaxation idea is refuted. The target ep8 fall and 9 of the 12 training falls happen with the reconstructed closing command c = 1 throughout, and the a7 dips seen in ep0 also occur in training without falls. The sign-integration model with step 0.2 is confirmed (R² = 0.975). The falls are sudden, from steady offset to -3 cm within 3 steps, at a steady gripper height. That pattern suggests rotation then release, not creep. I will check the cube's tilt angle (rotation away from upright, made symmetry-invariant) and the horizontal grip offset in the 15 steps before each fall. I will compare these with matched non-falling training holds, together with the eef rotation rate and vertical motion. If the cube tilts progressively before falling, and falls occur at larger horizontal offset or rotation rates, the mechanism is a torque or pivot slip.

```python
def tilt_deg(q):  # q (...,4) xyzw ; angle between world z and nearest cube axis
    x,y,z,w=q[...,0],q[...,1],q[...,2],q[...,3]
    # rotation matrix columns' z-components (third row)
    r20=2*(x*z-w*y); r21=2*(y*z+w*x); r22=1-2*(x*x+y*y)
    m=np.max(np.abs(np.stack([r20,r21,r22],-1)),-1)
    return np.degrees(np.arccos(np.clip(m,-1,1)))
def eef_rot_rate(qe):  # deg per step between successive eef quats
    d=np.abs(np.sum(qe[1:]*qe[:-1],-1)); return np.degrees(2*np.arccos(np.clip(d,-1,1)))
for nm,O,i,tf in [('tg',Otg,0,149),('tg',Otg,8,119),('tr',Otr,8,459),('tr',Otr,15,301),('tr',Otr,37,163),('tr',Otr,84,137)]:
    X=O[i]; tl=tilt_deg(X[:,3:7]); rr=eef_rot_rate(X[:,48:52]); hxy=np.linalg.norm(X[:,7:9],axis=1)
    sl=range(tf-14,tf+2,2)
    print(f"{nm} ep{i} fall@{tf}: tilt {[round(tl[t],1) for t in sl]}")
    print(f"      hxy(mm) {[round(hxy[t]*1e3,1) for t in sl]}  eef rot/step {[round(rr[t],2) for t in sl]}")
# reference: tilt and hxy during long stable holds
for nm,O,E in [('train',Otr,range(100)),('target',Otg,range(20))]:
    T=[];Hh=[]
    for i in E:
        m=(O[i,:,2]>0.845); 
        if m.sum()<50: continue
        T.append(np.median(tilt_deg(O[i,m,3:7]))); Hh.append(np.median(np.linalg.norm(O[i,m,7:9],axis=1)))
    print(nm,"stable-hold median tilt deg: q10 %.1f med %.1f q90 %.1f ; hxy mm q10 %.1f med %.1f q90 %.1f"%(*np.percentile(T,[10,50,90]),*(np.percentile(Hh,[10,50,90])*1e3)))
```
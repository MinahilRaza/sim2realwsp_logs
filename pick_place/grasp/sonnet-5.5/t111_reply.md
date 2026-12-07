HYPOTHESIS: The target gripper's integrated command runs about 3x slower, while the policy times its gripper commands for the fast gripper. Its closing→lift behaviour runs on arm cues while the slower fingers are still in transit, so it lifts and carries with open fingers and tips the carton. On release, the long opening dead time makes it let go too late along the -x sweep.

Run 109 separated two things. Rescaling finger velocity only in the 8 or 12 "switch" units removes E1's toggling side effect: the summed negative-z7 fraction falls to 0.75, against 0.80 for the original and 1.15 for full E1. But it also removes most of E1's arm effect. Over steps 7–12, +y is 2.7 against full E1's 2.2 and the original's 3.0, so the switch score was only a proxy. E1's arm hold and its gripper side effect both run through many first-layer units.

The principled next step is to localize: for each first-layer unit, apply E1's finger-speed rescaling to that unit alone. On target closing steps I measure the change in:
- the gripper drive (z7) at steps 2–6, where toggling arises;
- the carry (+y) and lift (+z) drive at steps 2–12.

If the arm hold comes mostly from units that do not lower z7, restricting E1 to them keeps the benefit without the toggling. The justification: these units correctly see the target's finger speed on the training scale, while units whose finger-speed reading only pushes the gripper channel into unseen gap/velocity combinations are left as they were.

I'll report how cleanly the two effects separate.

```python
# per-unit attribution of E1 on target closing steps 2..12
OBS=[];MASK26=[]
for e in range(20):
    tc=first_close(tg,e)
    if tc<0: continue
    OBS.append(tg['obs'][e][tc+2:tc+13]); MASK26.append(np.arange(11)<5)
OBS=np.concatenate(OBS); M26=np.concatenate(MASK26)
x,pre0,h0,pre1,h1,out=policy_forward(W0o,OBS)
inc=(2.5-1)*(x[:,62:64]@W0o['W0'][:,62:64].T + W0o['W0'][:,62:64]@(mu[62:64]/sd[62:64]))   # E1 increment of pre0 per unit [N,256]
Jm=lambda a: 0.05*a[:,:7]@J.T*100
base_arm=Jm(np.clip(out,-1,1)); base_z7=(h1@W0o['W2'][7]+W0o['b2'][7])
dz7=np.zeros(256); dy=np.zeros(256); dz=np.zeros(256)
for j in range(256):
    p=pre0.copy(); p[:,j]+=inc[:,j]
    hh0=np.tanh(p); hh1=np.tanh(hh0@W0o['W1'].T+W0o['b1']); o_=hh1@W0o['W2'].T+W0o['b2']
    dz7[j]=(o_[M26,7]-base_z7[M26]).mean(); am=Jm(np.clip(o_,-1,1))-base_arm; dy[j]=am[:,1].mean(); dz[j]=am[:,2].mean()
# full E1 for reference
_,_,_,_,h1E,outE=policy_forward(WE1,OBS); amE=Jm(np.clip(outE,-1,1))-base_arm
print(f"full E1: dz7(steps2-6) {((h1E@W0o['W2'][7]+W0o['b2'][7])[M26]-base_z7[M26]).mean():+.3f}  dy {amE[:,1].mean():+.3f} dz {amE[:,2].mean():+.3f}")
print(f"sum of per-unit: dz7 {dz7.sum():+.3f} dy {dy.sum():+.3f} dz {dz.sum():+.3f}")
order=np.argsort(dy)
print("top hold units (most negative dy): unit dy dz dz7")
for j in order[:12]: print(f"  u{j:3d} dy {dy[j]:+.3f} dz {dz[j]:+.3f} dz7 {dz7[j]:+.3f}")
print("units lowering z7 most:"); 
for j in np.argsort(dz7)[:8]: print(f"  u{j:3d} dz7 {dz7[j]:+.3f} dy {dy[j]:+.3f} dz {dz[j]:+.3f}")
A=[j for j in range(256) if dy[j]<0 and dz7[j]>-0.005]
print("set A size",len(A),"sum dy",dy[A].sum().round(3),"sum dz",dz[A].sum().round(3),"sum dz7",dz7[A].sum().round(3))
```
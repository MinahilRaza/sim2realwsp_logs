HYPOTHESIS: the larger target cube changes the grasp geometry and the finger-width reading. In the hold phase the policy then sits at a different equilibrium, 13 mm further in x and 8 mm lower in z, with a positive mean commanded motion.

Something doesn't add up. The mean commanded displacement in the hold phase is +4.5 mm/step in x and z in the target (0.9 mm/step in training), yet the hand stays still. I need to understand how this policy's actions turn into motion before using that commanded-displacement measure. I'll compare the summed commanded displacement with the actual displacement over several windows, and look at the gripper-to-cube offset in the hold phase and just before the lift, to see whether the target grasp differs.

```python
import numpy as np
np.set_printoptions(linewidth=220, precision=4, suppress=True)
# 1. cumulative commanded vs actual over windows in hold phase, target clean episodes
for nm,o,a,s in [('tr',o_tr,a_tr,s_tr),('tg',o_tg,a_tg,s_tg)]:
    rows=[]
    for e in good:
        idx = np.arange(200,499)
        if s[e,200:499].mean()<0.9: continue
        Js = np.array([jac(o[e,t,10:17]) for t in idx])
        cmd = np.einsum('nij,nj->ni', Js, 0.05*a[e,idx,:7])
        rows.append((cmd.sum(0)*1000, (o[e,499,45:48]-o[e,200,45:48])*1000, np.abs(o[e,200:499,31:38]).mean()))
    print(nm,'sum cmd mm (mean over eps)', np.mean([r[0] for r in rows],0),' actual displacement mm', np.mean([r[1] for r in rows],0), 'mean|qd|', np.mean([r[2] for r in rows]))
# 2. mean joint action in hold vs mean joint velocity
for nm,o,a,s in [('tr',o_tr,a_tr,s_tr),('tg',o_tg,a_tg,s_tg)]:
    A=[];V=[]
    for e in good:
        if s[e,200:499].mean()<0.9: continue
        A.append(a[e,200:499,:7].mean(0)); V.append(o[e,200:499,31:38].mean(0))
    print(nm,'mean a (hold)',np.mean(A,0),' mean qd',np.mean(V,0))
# 3. Does the arm respond to a constant action? look at the approach phase: ratio of integrated command vs actual over t=0..80
for nm,o,a in [('tr',o_tr,a_tr),('tg',o_tg,a_tg)]:
    cs=[];ac=[]
    for e in good:
        idx=np.arange(0,80)
        Js=np.array([jac(o[e,t,10:17]) for t in idx])
        cs.append((np.einsum('nij,nj->ni',Js,0.05*a[e,idx,:7]).sum(0))*1000)
        ac.append((o[e,80,45:48]-o[e,0,45:48])*1000)
    print(nm,'approach t0-80: sum cmd mm',np.mean(cs,0),' actual mm',np.mean(ac,0))
```
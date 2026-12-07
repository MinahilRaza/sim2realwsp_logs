HYPOTHESIS: Robot0's joint controller is underdamped in the target (kp = 50, ζ ≈ 0.5). The remaining question is whether my closed-loop model captures the target well enough to evaluate fixes.

The reach model reproduces the training rollouts closely: grip-site error of 3–5 mm after 17 steps for both arms. In the target, robot0's error grows to about 23 mm, and robot1's to 10 mm. So either the ζ = 0.525 joint model misses something in the target, or my approximate observation model (mainly joint acceleration) feeds the policy different inputs and the closed loop amplifies the gap. To separate these, I'll replay the recorded target actions open-loop through the joint model. If the open-loop grip-site paths match to a few mm, the dynamics model is right and the divergence comes from observation modelling, most likely acceleration. Then I'll compare the recorded and modelled acceleration observations directly. If open-loop also diverges, the target dynamics differ from a pure damping change and I need to re-examine them.

```python
def openloop(d, e, z0, z1=1.05, n=18):
    o0=d['obs'][e,0].astype(np.float64); Es=[disc(50,z0),disc(50,z1)]
    q=[o0[19:26].copy(),o0[69:76].copy()]; v=[o0[40:47].copy(),o0[90:97].copy()]
    pos=[[],[]]; accs=[[],[]]
    for t in range(n):
        a=d['actions'][e,t]
        for arm in [0,1]:
            E=Es[arm]; aa=a[0:7] if arm==0 else a[8:15]; g=q[arm]+0.05*aa
            qn=E[0,0]*q[arm]+E[0,1]*v[arm]+E[0,2]*g; vn=E[1,0]*q[arm]+E[1,1]*v[arm]+E[1,2]*g
            zz=z0 if arm==0 else z1
            accs[arm].append(50*(g-qn)-2*np.sqrt(50)*zz*vn)
            q[arm]=qn; v[arm]=vn
            Tm=fk(qn[None],fits[arm][4]); Rb=R.from_euler('z',fits[arm][3]).as_matrix()
            pos[arm].append(Rb@Tm[0,:3,3]+fits[arm][0:3])
    return np.array(pos[0]),np.array(pos[1]),np.array(accs[0]),np.array(accs[1])
for env,d,z0 in [('train',tr,1.05),('target',tg,0.525),('target z=1.05',tg,1.05)]:
    E0=[];E1=[];A0=[]
    for e in range(20):
        p0,p1,a0,a1=openloop(d,e,z0)
        E0.append(np.linalg.norm(p0-d['obs'][e,1:19,54:57],axis=1)); E1.append(np.linalg.norm(p1-d['obs'][e,1:19,104:107],axis=1))
        A0.append(np.abs(a0-d['obs'][e,1:19,47:54]).mean(1))
    print(env,'open-loop r0 err mm', (np.mean(E0,0)*1000).round(1))
    print(env,'open-loop r1 err mm', (np.mean(E1,0)*1000).round(1))
    print(env,'acc obs err r0', np.mean(A0,0).round(2))
```
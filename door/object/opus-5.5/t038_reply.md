HYPOTHESIS: Near-frictionless gripper–handle contact in the target. The network's finger regulator lets the fingers close to ~2 cm while turning. That squeezes the lever out and, through the network's finger-gated radial command, makes it push the hand outward along the lever (+1 to +4 force units, +0.25–0.5 mm/step drift). Over ~100 steps the hand slides off the 12.7 cm lever tip and the handle stalls near 1 rad.

The target rollouts give a clean closed-loop relation during turning with the hand on the lever. With fingers ≥3 cm, the network pushes inward (Frad −14 to −18) and the hand actually moves inward along the lever (−0.9 to −1.4 mm/step). With fingers 1.5–2.5 cm it pushes outward and the hand slides out (+0.25 to +0.5 mm/step). Below 1.5 cm the handle is being released (−0.017 rad/step). So raising the gripper's set point during turning should keep the hand on the lever through the network's own gating. A constant output shift would also open the fingers during approach, which changes approach arm actions a lot. I'd prefer the shift to follow an internal "turning has started" signal the network already computes. I'll search the second hidden layer (and the first) for units that separate pre-turn approach states from turning/pulling states, with low within-phase variance, over all training and target data.

```python
def collect(O,stride=2):
    ph=phases(O); X=[];P=[]
    for e in range(O.shape[0]):
        for t in range(0,500,stride):
            if ph[e,t]==0 and t>(first[e] if e<20 else 40)+30: continue  # approach only pre/at contact
            X.append(O[e,t]); P.append(ph[e,t])
    return np.array(X),np.array(P)
Xa_,Pa_=collect(O_tr); Xb_,Pb_=collect(O_tg)
Xall=np.r_[Xa_,Xb_]; Pall=np.r_[Pa_,Pb_]; Env=np.r_[np.zeros(len(Xa_)),np.ones(len(Xb_))]
_,_,H0,_,H1,_=policy_forward(Wc,Xall)
for lname,H in [('h0',H0),('h1',H1)]:
    m0=H[Pall==0].mean(0); m1=H[Pall==1].mean(0); m2=H[Pall==2].mean(0)
    s0=H[Pall==0].std(0); s1=H[Pall==1].std(0)
    score=np.abs(m1-m0)/(s0+s1+1e-3)
    idx=np.argsort(-score)[:8]
    for j in idx:
        print(lname,j,'score %.2f approach %.2f±%.2f turning %.2f±%.2f pulling %.2f±%.2f'%(score[j],m0[j],s0[j],m1[j],s1[j],m2[j],H[Pall==2,j].std()),
              ' tg-turning %.2f'%H[(Pall==1)&(Env==1),j].mean())
```
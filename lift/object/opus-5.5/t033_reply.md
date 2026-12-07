HYPOTHESIS: The target cube is larger and much heavier. While carrying, its extra weight (≈0.069 lift units) and the wider finger reading of the bigger cube (≈0.045 lift deficit) make the policy's height feedback (gain ≈0.15/cm) sag ~0.9 cm, so the cube ends at 0.837-0.85 instead of ~0.86.

The free-motion-only model cannot identify joint 1 (it gives an implausible 0.96 load in training carry), so I will not claim an absolute mass ratio; the extra load relative to training is robustly measured. The size-based finger component is not a vertical effect: the network's response to a narrower finger reading has large lateral and wrist parts (joint 0 +0.086, joint 2 +0.115, joint 6 −0.121). Adding it as a constant would bias lateral motion, so I drop E1+finger. Scaling E1 gives predicted rises of 0.44 cm (×1), 0.66 cm (×1.5) and 0.88 cm (×2). The approach is unaffected in every case (|Δa| ≤ 0.001), and the side effects in table and empty states grow proportionally. Before choosing the magnitude, I will check that the gate (unit 125) never fires while the gripper is open near the cube in any recorded episode, where an upward bias could block a descent or regrasp. I will also check how it behaves in the steps around lift-off. If h125 > 0 with an open gripper near the cube in < 1% of such states, the gate is safe for a stronger anticipation.

```python
def gate_audit(D,nE):
    O=D['obs'][:nE].reshape(-1,60); H=h1_of(O)[:,125]; sep=O[:,56]-O[:,57]; d=np.linalg.norm(O[:,7:10],axis=1)
    g=(H+1)/2
    open_near=(sep>0.075)&(d<0.05)
    print(' open&near: n=%d, frac g>0.5 %.4f, mean g %.4f, p99 g %.3f'%(open_near.sum(),(g[open_near]>0.5).mean(),g[open_near].mean(),np.percentile(g[open_near],99)))
    open_any=(sep>0.075)
    print(' open any: frac g>0.5 %.4f'%((g[open_any]>0.5).mean()))
    # gate at lift-off: first step cube rises >3mm above rest
    lo=[]
    for e in range(nE):
        o=D['obs'][e]; rest=o[60,2]; T=np.where(o[:,2]>rest+0.003)[0]
        if len(T): t=T[0]; lo.append(g.reshape(nE,500)[e,max(t-3,0):t+3])
    lo=np.array(lo); print(' gate around lift-off (t-3..t+2) mean:',lo.mean(0).round(3))
for lab,D,nE in [('train',tr,100),('target',tg,20)]:
    print(lab); gate_audit(D,nE)
```
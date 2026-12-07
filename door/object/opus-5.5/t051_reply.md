HYPOTHESIS: In the target the handle pushes back on the gripper during turning, through a restoring spring and/or friction. The gripper is pushed off it, ending about 2.4 cm lower and 1.7 cm further in y than in training (handle_to_eef z 0.030 vs 0.006 m, y -0.029 vs -0.012 m). The policy's turning drive collapses in those displaced, narrow-finger states.

Early in matched episodes 0, 3 and 13 the handle turns at about the same rate in both environments. Over the turn, though, the target gripper drifts away from the handle (z offset stays at 0.01-0.015 and y grows more negative), while the training gripper follows the lever down. The target successes keep the training geometry ([-0.017, -0.017, 0.007]).

To separate "more resisting force" from "different contact geometry", I will use the arm as a force sensor. Under the joint impedance controller, the gap between the commanded step (q + 0.05a) and the joint position actually reached grows with external load. I will compare this tracking residual in free space, where it should match across environments, and in the turning phase binned by handle angle. A clearly larger residual in the target at the same handle angle, growing with angle like a spring, would confirm a stiffer or spring-loaded handle.

```python
def residual(o,a):
    q=o[:,:,S('joint_pos')]; r = q[:,1:]-(q[:,:-1]+0.05*a[:,:-1,:7])
    return r
rtr, rtg = residual(otr,atr), residual(otg,atg)
d_tr=np.linalg.norm(otr[:,:-1,S('handle_to_eef_pos')],axis=-1); d_tg=np.linalg.norm(otg[:,:-1,S('handle_to_eef_pos')],axis=-1)
free_tr = d_tr>0.15; free_tg = d_tg>0.15
print('free space residual mean |r| train', np.abs(rtr[free_tr]).mean(0).round(4), '\n                         target', np.abs(rtg[free_tg]).mean(0).round(4))
for name,o,r,a in [('train',otr,rtr,atr),('target',otg,rtg,atg),('tg succ',otg[[1,19]],rtg[[1,19]],atg[[1,19]])]:
    h=o[:,:-1,hq][...,0]; hgv=o[:,:-1,hg][...,0]
    print(name)
    for lo,hi in [(0.05,0.3),(0.3,0.6),(0.6,0.95),(0.95,1.3)]:
        s=(h>=lo)&(h<hi)&(hgv<0.05)
        if s.sum()<5: continue
        print(f'   hq[{lo},{hi}) n={s.sum():5d} mean r {r[s].mean(0).round(4)}  mean 0.05a {(0.05*a[:,:-1,:7][s]).mean(0).round(4)}')
```
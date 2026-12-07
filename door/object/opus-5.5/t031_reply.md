HYPOTHESIS: Lower gripper–handle friction in the target. In training the lever, held by friction, blocks the fingers at 3–4 cm. The network has learned to read this wide finger opening (gripper_qpos) as "I hold the handle", which gates its strong press-down and inward push. In the target nothing holds the fingers open, so the policy's near-zero, mixed-sign gripper commands let them drift closed. That both loses the lever physically and switches the network out of its turning mode.

The two target successes support this. In ep 1 the fingers happened to reopen to 3.9–4.0 cm at t ≈ 101. The commanded press immediately returned to training levels (tangential −23 to −32, axial +27 to +49) and the hand stayed on the lever (radial 10–12.7 cm) until the handle reached 1.57. In failure ep 3 the fingers kept closing (2.6 → 0.9 cm), the press stayed weak (−7 to −15) and the hand slid out to 15 cm radially. So one candidate fix is to recalibrate the gripper output so the fingers stay open around the lever while turning, reproducing the finger state the network expects. Whether a simple output shift works depends on how a7 is distributed by phase. It must stay positive enough during approach (fingers are mostly closed before contact in training) and during the pull (where the policy clamps). I'll print a7 percentiles and finger openings per phase in both environments.

```python
def phases(O):
    hq=O[...,13]; hg=O[...,6]; d=np.linalg.norm(O[...,10:13],axis=-1)
    ph=np.full(hq.shape,-1)
    T=np.arange(O.shape[1])[None,:]
    # first contact proxy: first step where hq>0.02 or d<0.04
    ph[(hq<0.05)&(hg<0.02)]=0                      # approach / pre-turn
    ph[(hq>=0.05)&(hq<1.3)&(hg<0.06)]=1            # turning
    ph[(hq>=1.3)|(hg>=0.06)]=2                     # pulling / open
    return ph
for name,O,A in [('tr',O_tr,A_tr),('tg',O_tg,A_tg)]:
    ph=phases(O)
    for p,nm in [(0,'approach'),(1,'turning'),(2,'pulling')]:
        m=ph==p; a=A[...,7][m]
        print(name,'%-9s n %6d a7 pct5/25/50/75/95 %s  frac>0 %.2f  frac>0.3 %.2f frac>0.5 %.2f | fing median %.4f'%(nm,m.sum(),np.percentile(a,[5,25,50,75,95]).round(2),(a>0).mean(),(a>0.3).mean(),(a>0.5).mean(),np.median(O[...,60][m])))
```
HYPOTHESIS: The target pot body is ~1.2x larger (handles 2.8 cm higher, 1.4 cm further out); the policy's feed-forward descent brings the fingertips onto the top of the handle loop earlier (while the down command is still strong) and further inboard than in training, where the hand wedges instead of sliding onto the bar as it does in training.

Candidate 3 removes the t=0 bursts from 12→5 (arm0) and 6→5 (arm1) early steps in the target, covers 20/21 stall onsets (one lost — I need to see which), and leaves training grasp/hold phases untouched (0.0000 on-fraction while grasped). Two numbers need scrutiny before choosing: (a) the "pre-grasp on fraction 0.25" is dominated by the 4–5 training failure episodes that stall for the whole episode (the notes' 2.2% was for successful approaches) — I will recompute for grasping arms only; (b) the max |da| of 1.8 in nominally gate-off states and the remaining early gate-on steps — I will list where they occur (near-threshold gate values vs genuinely off states) to make sure the gate is not leaking into normal approach behaviour.

```python
def leak_report(Wt, g0t, g1t, g0r, g1r, label):
    print('=====', label)
    # pre-grasp on fraction for arms that did grasp (train)
    for r,garr in ((0,g0r),(1,g1r)):
        on_=garr>0; grasped=PH_tr[:,:,2+r]; did=grasped.any(1); first_g=grasped.argmax(1)
        tt=np.arange(500)[None,:]; pre=(tt<first_g[:,None])&did[:,None]
        print(f' train arm{r} (grasping eps n={did.sum()}): on frac pre-grasp {on_[pre].mean():.4f}, on steps {int(on_[pre].sum())}, eps with any pre-grasp on {int((on_&pre).any(1).sum())}, median on-steps in those {np.median((on_&pre).sum(1)[(on_&pre).any(1)]) if (on_&pre).any() else 0}')
    # early target steps
    for r,garr in ((0,g0t),(1,g1t)):
        idx_=np.argwhere(garr[:,:10]>0)
        col=65 if r==0 else 115; up=15 if r==0 else 18
        for e,t in idx_: print(f'   early on: seed {int(tg["seed"][e])} arm{r} t={t} gq={O_tg[e,t,col]:.4f} up={O_tg[e,t,up]*1000:.1f}mm gate={garr[e,t]:.2f}')
    # big deviations in gate-off states
    for lab,O,g0_,g1_ in (('train',O_tr,g0r,g1r),('target',O_tg,g0t,g1t)):
        ao=policy_act(Worig,O.reshape(-1,119)); an=policy_act(Wt,O.reshape(-1,119))
        gmax=np.maximum(g0_,g1_).reshape(-1); off=gmax<0
        da_=np.abs(an-ao).max(1)
        print(f' {lab}: off states with max|da|>0.2: {(da_[off]>0.2).mean():.4f}; of those, gate in (-0.9,0): {((gmax<0)&(gmax>-0.9)&(da_>0.2)).sum()} vs gate<-0.9: {((gmax<-0.9)&(da_>0.2)).sum()}; >0.5 with gate<-0.9: {((gmax<-0.9)&(da_>0.5)).sum()}')
leak_report(Wcur, g0_tg, g1_tg, g0_tr, g1_tr, 'cand2'); leak_report(W3, g0_tg3, g1_tg3, g0_tr3, g1_tr3, 'cand3')
```
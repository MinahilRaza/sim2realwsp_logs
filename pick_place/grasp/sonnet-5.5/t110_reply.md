HYPOTHESIS: The target gripper's integrated command runs about 3x slower, while the policy times its gripper commands for the fast gripper. Its closing→lift mode switch fires on arm cues while the slower fingers are still in transit, so it lifts and carries with open fingers and tips the carton. On release, the long opening dead time makes it let go too late along the -x sweep.

Run 108 reveals a real side effect of E1 on the gripper channel. At step 3 after the first close, where the trajectory has not yet diverged so the prediction is valid, E1 drives z7 negative in 20% of target episodes. The original policy does this in 0%, and so does training. In seed 2, a target success, z7 goes negative for 5 of steps 3–7. In closed loop the slow gripper would reverse and the grasp would be delayed: the same toggling seen in failures 10 and 21.

The cause is that E1 rescales finger velocity for all 256 layer-1 units. The pathway to the gripper output then sees fast finger motion together with a wide gap, a combination it rarely saw in training, and it eases off the close.

The fix is to apply the rescaling where it is physically needed. I'll rescale finger velocity by 2.5 only in the switch units that implement the closing→lift decision (the top 8 or 12 from run 103), so the mode switch perceives finger speed on the training scale while the rest of the network is untouched.

This run compares, on the target, the original, full E1, and switch-only rescaling (8 and 12 units):
- negative-z7 fraction during closing (should match the original);
- lift-mode score for seeds 0 and 18 (should drop as with E1);
- y,z motion at steps 2–6 and 7–12;
- in training, the lift-mode score after contact (should stay about 1).

Switch-only is preferred if it keeps E1's hold on the switch without the z7 toggling.

```python
top12=list(np.argsort(-np.abs(D.mean(0))*np.minimum(cons,3))[:12])
WS8=amp_switch(W0o,sw8,2.5); WS12=amp_switch(W0o,top12,2.5)
variants=[('orig',W0o),('E1 full',WE1),('S8 x2.5',WS8),('S12 x2.5',WS12)]
for lab_,W in variants:
    nf,_=neg_frac(W,tg,range(20)); 
    sc=[]; m26=[]; m712=[]
    for s in [0,18,9,22]:
        e=tseeds.index(s); tc=first_close(tg,e); o=tg['obs'][e]
        sc.append(lift_score(W,o[tc+9:tc+13]).mean())
        m26.append(wmot(W,o[tc+2:tc+7]).mean(0)[1:3]); m712.append(wmot(W,o[tc+7:tc+13]).mean(0)[1:3])
    l_=[]
    for e in range(100):
        tc=first_close(tr,e); g=tr['phase_first_step'][e][1]
        if tc<0 or g<0 or g>tc+8: continue
        l_.append(lift_score(W,tr['obs'][e][tc+9:tc+13]).mean())
    print(f"{lab_:9s} TARGET z7<0 frac steps1-10 {np.round(nf,2)} sum {nf.sum():.2f} | lift score steps 9-12 seeds 0,18,9,22 {np.round(sc,2)} | (y,z) steps2-6 {np.round(np.mean(m26,0),1)} steps7-12 {np.round(np.mean(m712,0),1)} | TRAIN lift after contact med {np.median(l_):.2f}")
```
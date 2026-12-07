HYPOTHESIS: The target handle has a return spring (with stiction) that the training handle lacks, so the lever no longer lodges between the fingers and holds them open. The policy's own gripper loop then closes the fingers to its set point (about 0.019 m per finger in target turning), and its turning drive, gated by finger width, collapses.

The gripper loop matters because the fingers settle where the policy's gripper command changes sign. In target turning states that set point is about 0.019 m per finger (median), which gives exactly the observed width of about 0.04 m. Turning strength at that set point is only 0.29. In training the lever props the fingers wider than the policy's set point (0.026), so the policy sees wide fingers and pushes (strength 1.26-1.5). Shifting the gripper output bias by -0.6 moves the target set point to 0.035 per finger and raises strength to 0.73.

This also shows why an input-side offset on the finger reading would not work: the gripper loop would re-close the fingers to the same perceived set point. I am saving these findings to the notes now. I will also measure, per phase, how a global gripper-bias shift changes behaviour in training and target states: approach, engage, turn, pull and open. That is the cost side of the gripper-bias candidate and decides whether it needs gating to the turning phase.

```python
open('/work/notes.md','a').write("""
## Findings (runs 49-64)
- Handle/door kinematics identical (handle_pos vs hq same). Hinge: no closer (target ep7 door stays 0.182 for 200 steps).
- TARGET HANDLE HAS RETURN SPRING: train never dhq<-0.005 in 0.1<hq<1.45 (0/8738); target 14% steps, down to -0.098/step; released handle returns to 0.
- Train: lever lodges between fingers during turn (finger asym>2mm 98% of 0.2-0.5 rad steps), props fingers open (w~0.062). Target failures: asym 0%, fingers close freely (w~0.04). Target successes 1,19 had asym ~50%.
- Turning-drive (projection of a[0:7] on train turning dir u=[.47 .59 .23 .49 -.02 .36 .07]): target 0.40 vs train-NN 1.46.
  Swaps: train WIDTH -> 0.92 (asym irrelevant 0.36); rel offset xyz -> 0.74; both -> 1.13. Gap spread over ~40 h1 units (no single unit).
- Gripper servo ~sign-driven (target free fingers: neg cmd +0.0006-0.0008 width/step, pos -0.0008..-0.0012). Fingers settle at policy's gripper set point (cmd=0 crossing):
  target turning set point f=0.019 (strength 0.29); b2[7] shift -0.2/-0.4/-0.6 -> f 0.024/0.030/0.035, strength 0.47/0.61/0.73. Train set point 0.026 -> 0.038.
  => input-side offset on finger reading would be undone by gripper loop.
""")
lab_tr=phase_labels(otr); lab_tg=phase_labels(otg)
def phase_report(Wd, shift7=0.0):
    out={}
    for name,o,lab in [('train',otr,lab_tr),('target',otg,lab_tg)]:
        for p in ['approach','engage','turn','pull','open']:
            X=o[lab==p]; 
            if len(X)>2000: X=X[np.random.default_rng(1).choice(len(X),2000,replace=False)]
            A0=policy_act(W0,X); A1=np.clip(policy_forward(Wd,X)[5]+np.r_[np.zeros(7),shift7],-1,1)
            out[(name,p)]=(np.abs(A1[:,:7]-A0[:,:7]).mean().round(3), (A0[:,7]>0).mean().round(2), (A1[:,7]>0).mean().round(2))
    return out
for sh in [-0.2,-0.4,-0.6]:
    r=phase_report(W0, sh); print('shift',sh); 
    for k,v in r.items(): print('   ',k,'|da_arm|',v[0],' frac grip>0 orig',v[1],'->',v[2])
```
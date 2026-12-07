HYPOTHESIS: The target gripper's integrated command runs about 3x slower, while the policy times its gripper commands for the fast gripper. Its layer-1 "mode switch" from closing (descend and pull) to lift/carry flips about 8–10 steps after the close command on arm-state cues. In the target, the fingers are still in transit then (gap 6.4–5.7 cm), so it lifts and carries with open fingers and tips the carton. Release has the matching lag.

Run 103 found the switch. Twelve layer-1 units change consistently between closing mode and lift mode in training (differences of about 1.0–1.3, consistency 2–3). Projected onto them:
- target failures 0 and 18 reach lift-mode scores of 0.8–1.0 at steps 9–12, with the gap still 6.4–5.7 cm;
- target successes 5 and 13 stay near closing mode (0.1–0.3);
- seed 1 hovers around 0.5.

This links the switch timing to the grasp outcome. The switch units already read finger velocity (weights up to 0.79), but more weakly than the arm cues.

The gap is not a safe switch cue: training contact gaps range 3.1–6.3 cm depending on grip orientation, so a gap threshold would block legitimate wide grips. Finger velocity is the physically right cue: fingers still moving means no grasp yet, and in both environments it drops to zero at contact.

This run measures the switch score at steps 1–12 for target seeds under three versions:
- the original policy;
- the current edit (E1);
- E1 plus amplified finger-velocity reading in the eight switch units only (×2 and ×3).

In training I check that closing-mode scores at steps 2–4 and lift-mode scores at steps 9–12 (past contact, fingers stopped) stay as they are.

The amplification is justified if it keeps seeds 0 and 18 in closing mode until the gap nears contact, without changing training after contact. If E1 alone already does this, no extra edit is needed. If even ×3 cannot hold the mode, the velocity route is too weak.

```python
mu=NORM['obs_mean'];sd=np.sqrt(NORM['obs_var']+NORM['epsilon'])
def amp_switch(Wbase, units, m):
    W={n:Wbase[n].copy() for n in NAMES}
    # scale the (already E1-scaled) finger-velocity input weights of selected units; keep x=0 point fixed in raw velocity (v=0 -> same pre-activation)
    old=W['W0'][units][:,62:64].copy()
    W['W0'][np.ix_(units,[62,63])]=old*m
    W['b0'][units]+= (m-1)*old@(mu[62:64]/sd[62:64])
    return W
sw8=list(top[:8]); CMm=CM.mean(0)[sw8]; LMm=LM.mean(0)[sw8]
def lift_score(W,o):
    _,_,h0,_,_,_=policy_forward(W,o); return ((h0[:,sw8]-CMm)/(LMm-CMm)).mean(1)
WA2=amp_switch(WC,sw8,2.0); WA3=amp_switch(WC,sw8,3.0)
for s in [0,18,9,22,1,5,13]:
    e=tseeds.index(s); tc=first_close(tg,e); o=tg['obs'][e][tc+1:tc+13]
    print(f"seed {s}: orig {np.round(lift_score(W0o,o),1)}\n          E1   {np.round(lift_score(WC,o),1)}\n          A2   {np.round(lift_score(WA2,o),1)}\n          A3   {np.round(lift_score(WA3,o),1)}")
for nm_,W in [('orig',W0o),('E1',WC),('A2',WA2),('A3',WA3)]:
    c_=[];l_=[]
    for e in range(100):
        tc=first_close(tr,e); g=tr['phase_first_step'][e][1]
        if tc<0 or g<0 or g>tc+8: continue
        sc=lift_score(W,tr['obs'][e][tc+2:tc+13]); c_.append(sc[0:3].mean()); l_.append(sc[7:11].mean())
    print(f"TRAIN {nm_}: closing-mode steps 2-4 score med {np.median(c_):+.2f} | lift-mode steps 9-12 med {np.median(l_):+.2f} p10 {np.percentile(l_,10):+.2f}")
```
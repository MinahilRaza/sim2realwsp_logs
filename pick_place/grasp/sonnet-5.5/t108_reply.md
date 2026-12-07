HYPOTHESIS: The target gripper's integrated command runs about 3x slower, while the policy times its gripper commands for the fast gripper. Its closing→lift mode switch fires on arm cues while the slower fingers are still in transit, so it lifts and carries with open fingers and tips the carton. On release, the long opening dead time makes it let go too late along the -x sweep.

Run 106 settles the release comparison:
- A uniform a7 bias does not fix seeds 4 and 17 (target landings stay 6 of 8, at Δ = -0.5 and -1.0). It also delays the first close in 19–20 of 20 target episodes, by 7–12 steps on average, which is harmful when closing is already the bottleneck.
- The unit-235 gate in the current edit lands all 8 target carries inside, with no early-open runs.

But the current edit delays the first sustained close in 4 target episodes (max 18 steps). In the training environment it gives 72 of 75 landings, against 74 of 75 for the gate alone in run 88. So E1, or the gate's small residual near its baseline, is touching pre-close behaviour.

Before the close the fingers are static, so E1 should be inert there. The likely culprit is the gate's residual: unit 235 sits around -0.9 rather than -0.99 at the start bin, which subtracts about 0.1–0.15 from a z7 that hovers near zero.

This run separates E1-only from R235-only for the close-timing shifts in the target, lists the affected seeds, and prints unit 235's value at the original close onset. If R235 causes the delays and unit 235 there is about -0.9, moving the gate's zero point to unit 235's typical start-bin value removes them at negligible cost to the release lead. I'll recheck the lead afterwards.

```python
WE1=make_E1(2.5)
WR={n:W0o[n].copy() for n in NAMES}; WR['W2'][7,235]-=1.25; WR['b2'][7]-=1.25*0.99
for lab_,W in [('E1 only',WE1),('R235 only',WR),('both',WC)]:
    out=[]
    for e in range(20):
        o=tg['obs'][e]; z7o=z7_of(W0o,o); z7n=z7_of(W,o)
        tc_o=onset_sustained(z7o,5,495,4); tc_n=onset_sustained(z7n,5,495,4)
        if tc_o>0 and tc_n>0 and tc_n!=tc_o:
            _,_,_,_,h1,_=policy_forward(W0o,o[[tc_o]])
            out.append(f"seed {tseeds[e]} {tc_o}->{tc_n} (u235 at orig onset {h1[0,235]:+.2f}, z7 orig at onset {z7o[tc_o]:+.2f}, fingers qvel {np.round(o[tc_o,62:64],3)})")
    print(lab_,":",len(out)); [print("   ",x) for x in out]
U=[]
for nm,d,eps in [('TRAIN',tr,range(100)),('TARGET',tg,range(20))]:
    for e in eps:
        tc=first_close(d,e)
        if tc>12: U+=list(H1[(nm,e)][tc-12:tc+1,235])
U=np.array(U); print("u235 in the 12 steps before first close: p5/p25/p50/p75/p95",np.round(np.percentile(U,[5,25,50,75,95]),3))
```
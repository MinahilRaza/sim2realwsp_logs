HYPOTHESIS: The target gripper's integrated command runs about 3x slower, while the policy times its gripper commands for the fast gripper. Its closing→lift mode switch fires on arm cues while the slower fingers are still in transit, so it lifts and carries with open fingers and tips the carton. On release, the long opening dead time makes it let go too late along the -x sweep.

Run 105 is mixed for the closing fix. Over target steps 7–12, E1 and A2 move seeds 22, 5, 13 and 17 toward closing-like motion (more descent, less +y). Seeds 0 and 18 stay lift-like on the recorded states (+3.4 to +3.9 cm/step in y, against +5.3 originally and -0.6 in training closing mode). Those recorded states already contain the original policy's lift motion, so this open-loop test cannot show the closed-loop divergence that E1's stronger hold at steps 2–6 would create. The result supports E1's direction but not a full fix, and I can't validate it further without a simulator.

A2 (extra switch-unit velocity gain) adds little at the action level and has no physical basis beyond E1's measured speed ratio, so I won't adopt it. For closing, the comparison is E1 (k=2.5, adopted) against a uniform close-lead bias (run 99: unselective, 8 of 20 onsets far too early at δ=0.5, rejected).

This run finishes the release comparison and re-checks the combined edit, computed directly from the saved weights rather than the run-87 formula:
- Uniform a7 bias (Δ = -0.5, -1.0) against the unit-235 gate (current edit). I report target landings for the 8 carries, sustained early-open runs before carry onset, and how much the first close is delayed.
- The current edit in both environments: landing counts under each environment's gripper model, and first-close timing changes.

The gate should match or beat the uniform shift on landings without delaying closes. The uniform shift is expected to delay closes.

```python
def release_eval(W, name, extra=0.0):
    d,eps,s,uc=P[name]; inn=0;n=0;spur=0;dcl=[]
    for e in eps:
        o,a,ph=d['obs'][e],d['actions'][e],d['phases'][e]
        z7=z7_of(W,o)+extra; z7o=z7_of(W0o,o)
        tc_o=onset_sustained(z7o,5,495,4); tc_n=onset_sustained(z7,5,495,4)
        if tc_o>0 and tc_n>0: dcl.append(tc_n-tc_o)
        t0=open_cmd(o,a,ph)
        if t0<0: continue
        tf_rec=finger_open_step(o,t0)
        if tf_rec<0: continue
        g=d['phase_first_step'][e][1]; c3=d['phase_first_step'][e][3]
        tf,_=pred_open2(np.clip(z7,-1,1),g,tf_rec,s,uc)
        xy=o[min(tf+2,499),7:9]+LANDE[name]; n+=1; inn+=inside(xy)
        lf=d['phase_first_step'][e][2]
        if lf>0 and c3>lf and onset_sustained(-z7,lf,c3-8,6)>0: spur+=1
    dcl=np.array(dcl)
    return n,inn,spur,dcl
for lab_,W,ex in [('orig',W0o,0.0),('uniform -0.5',W0o,-0.5),('uniform -1.0',W0o,-1.0),('CURRENT E1+R235',WC,0.0)]:
    for name in ['TARGET','TRAIN']:
        n,inn,spur,dcl=release_eval(W,name,ex)
        print(f"{lab_:16s} {name:6s} landed-in {inn}/{n} | sustained(6) open runs between lift and carry-8: {spur} | first sustained close shift: mean {dcl.mean():+.1f} max {dcl.max():+d} (#delayed {np.sum(dcl>0)}, #earlier {np.sum(dcl<0)})")
```
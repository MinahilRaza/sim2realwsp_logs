HYPOTHESIS: The target's rigid contacts break the sloppy learned grasps (pop-outs, wedges, deadlocks, slow slip); the saved edit unfreezes stuck states and lifts asymmetric holds while leaving clean episodes essentially unchanged, at the cost of slightly weaker gripper chatter in moderately tilted holds (from halving the tilt gain).

The ep1 flips are chatter-level (original |a7| median 0.07, max 0.14, new values ≈ −0.05 on alternate steps during t=259–323 while the strongly tilted late window keeps a7>0 in 100% of steps), they come from Edit A′ (halved tilt cue at moderate tilt), and the "lift-phase" changes are 2 steps in ep18's late lift inside its stuck phase — both acceptable. One last check on Edit B: during the closing transient one finger touches first and the fingers are briefly asymmetric, so B alters 1–8 steps right after contact in several target episodes (e.g. a one-step downward command); I will verify on each target episode that the cumulative predicted eef rise over the 12 steps after closing is not materially reduced relative to the original policy, and that the gripper command stays positive there. If the cumulative lift changes by less than ~1 mm and a7 stays closed, I finalise the notes and submit A′+B+C.

```python
print("cumulative predicted dz (mm) over t_close..t_close+12 and min a7 there, orig vs edit")
for e in range(20):
    s=grasp_stats(otg,atg,e); tc=s['t_close']; o=otg[e,tc:tc+13]
    a0=policy_act(Worig,o); a1=policy_act(W,o)
    print("ep%2d: cum dz orig %+.1f edit %+.1f | a7 min orig %+.2f edit %+.2f | steps with |da|>0.3: %d"%(e,deef(a0)[:,2].sum(),deef(a1)[:,2].sum(),a0[:,7].min(),a1[:,7].min(),(np.abs(a1-a0).max(1)>0.3).sum()))
# training: distribution of cumulative dz change after closing
dd=[]
for e in range(100):
    s=grasp_stats(otr,atr,e); tc=s['t_close']
    if tc<0: continue
    o=otr[e,tc:tc+13]; dd.append(deef(policy_act(W,o))[:,2].sum()-deef(policy_act(Worig,o))[:,2].sum())
dd=np.array(dd); print("TRAIN cum dz change after closing: mean %+.2f mm, min %+.2f, max %+.2f, frac < -1mm %.2f"%(dd.mean(),dd.min(),dd.max(),(dd<-1).mean()))
with open('/work/notes.md','a') as f:
    f.write("""
## Runs 67-74: final validation of A'+B+C (current /work/edited == /work/best_4)
- Deadlocks: orig policy outputs ~0 motion (pred lateral 0.03 mm/step, dz~0). Edited: rises (+0.13..+1.0 mm/step) and moves 0.5-1.1 mm/step, toward cube in tr89/tr84/tg15/tr22, opens gripper in tg15/tr84; regrasp of side-lying cube uncertain (weak velocity feedback, rise stalls after +1-2cm in train deadlocks).
- Clean target eps (17): zero steps with |da|>0.3; approach 0.0% changed; hold a7 sign fractions ~unchanged (ep1 0.83->0.74 only chatter-level flips |a7|<0.14, late tilted window stays 1.00).
- Train: approach 0.0% >0.3, hold 0.2% >0.3, a7 flips 1.4% (chatter), stuck/recovery 68% changed (intended).
- Predicted target outcomes: ep6 (asym hold) lifts (+0.93 mm/step); ep16 wedge lifts/releases -> recovery; ep15 frozen -> rises/opens, regrasp uncertain; ep18 recovers earlier; hold margin +~4.5mm.
""")
```
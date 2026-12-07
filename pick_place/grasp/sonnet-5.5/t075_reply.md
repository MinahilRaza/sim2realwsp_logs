HYPOTHESIS: The target gripper's command slews about 3x more slowly, so closing takes about 14 steps instead of about 6. The policy's carry onset is probably triggered by the finger gap shrinking past about 0.06 m, not by contact. In the slow target that threshold is crossed about 6 steps before the fingers actually reach the carton, so the arm leaves early.

The selectivity search found a candidate anticipation unit. Layer-1 unit 215 jumps from −0.55 to +0.5 about 10 steps before the close command and stays high through closing; its arm effect is small (0.014). It is not strongly selective, though: −0.3 during holding versus −0.9 in the approach. Any grasp-anticipation readout would therefore also push the gripper toward "closed" during the carry, delaying release, so it would need careful baselining. Before adding anticipation I need to know what actually triggers the premature carry. If it is the gap, closing earlier would also make the carry start earlier, which would be self-defeating. If it is time, joint velocity or relative pose, anticipation helps. I will test causally on recorded target closing states. In the premature-carry states (+6..+14 of seeds 0, 9, 10, 14, 18) I set the gap back to 0.075 (just started closing); in early-closing states I set it forward to 0.05. In each case I measure the finger-axis and vertical carry drive, and I repeat with the finger velocity set to 0. A carry drive that follows the gap would mean the trigger is the gap, so anticipation alone is unsafe and the fix should change how the policy reads the gap.

```python
def set_gap(S,gap):
    o=S.copy(); o[:,60]=gap/2; o[:,61]=-gap/2; return o
def set_v(S,v):
    o=S.copy(); o[:,62]=-v/2; o[:,63]=v/2; return o
print('SA (premature carry states) actual gap mean %.3f, SB (early closing) gap mean %.3f'%((SA[:,60]-SA[:,61]).mean(),(SB[:,60]-SB[:,61]).mean()))
for nm,S in [('SA',SA),('SB',SB)]:
    print(nm,'orig:',np.round(gframe_motion(W,S),3))
    for gp in [0.079,0.07,0.06,0.05,0.045]:
        print(f"  {nm} gap->{gp}: {np.round(gframe_motion(W,set_gap(S,gp)),3)}   with v=0: {np.round(gframe_motion(W,set_v(set_gap(S,gp),0.0)),3)}")
```
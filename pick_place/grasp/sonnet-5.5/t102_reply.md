HYPOTHESIS: The target gripper's integrated command runs about 3x slower, while the policy times its gripper commands for the fast gripper. The fingers reach the carton too late after the close command, so the policy lifts and carries with open fingers and tips the carton. On release, the matching lag makes it let go too late along the -x sweep.

Run 100 refutes my loop explanation for training's pre-closing. During the hover, finger velocity has almost no effect on z7: the fraction of steps with z7>0 is 0.328 recorded, 0.333 with velocity divided by 2.5, and 0.341 with velocity set to 0. The gap acts as negative feedback: a fully open gap raises z7 (median +0.01 against -0.35). So E1 cannot restore pre-closing, and the target's lower hover z7 must come from other inputs.

A puzzle to keep in mind: with only 33% positive steps, a sign-integrating gripper would not net-close. So either training's positive pulses cluster just before the sustained close, or the gripper integrates the action magnitude. If the latter, my integrator model (sign-based, from memory) is wrong in its details, though its release-delay fit still holds empirically.

This run explains why target hover z7 is lower. For the matched seeds whose first sustained close falls on the same step in both environments (0, 1, 3, 4, 5, 13, 17, 18), I compare hover z7 in training vs target. I also swap groups of inputs (gripper, joints, end-effector, carton) from training into the target observations, to see which group accounts for the difference.

If the arm or carton inputs carry it, the difference was caused earlier in the episode, by the slower gripper's effect on the approach. If nothing accounts for it, the hover z7 difference is noise, and pre-closing must be about how the gripper integrates the command rather than what the policy commands.

```python
groups={'gripper':slice(60,64),'joints':slice(14,49),'eef':slice(49,60),'milk_rel':slice(0,7),'milk_abs':slice(7,14)}
pairs=[]
for s in [0,1,3,4,5,13,17,18]:
    e=tseeds.index(s); tct=first_close(tr,s); tcg=first_close(tg,e)
    if abs(tct-tcg)>1: continue
    pairs.append((s,tr['obs'][s][tct-15:tct],tg['obs'][e][tcg-15:tcg],tr['actions'][s][tct-15:tct,7],tg['actions'][e][tcg-15:tcg,7]))
print("pairs",[p[0] for p in pairs])
Otr=np.concatenate([p[1] for p in pairs]); Otg=np.concatenate([p[2] for p in pairs])
ztr=z7_of(W0o,Otr); ztg=z7_of(W0o,Otg)
print(f"train z7 med {np.median(ztr):+.2f} frac>0 {np.mean(ztr>0):.2f} | target z7 med {np.median(ztg):+.2f} frac>0 {np.mean(ztg>0):.2f}")
for gname,sl in groups.items():
    o=Otg.copy(); o[:,sl]=Otr[:,sl]; z=z7_of(W0o,o)
    print(f"  target with TRAIN {gname:9s}: z7 med {np.median(z):+.2f} frac>0 {np.mean(z>0):.2f}  | mean |norm diff| of group {np.abs(normalize(Otr)[:,sl]-normalize(Otg)[:,sl]).mean():.3f}")
for s,ot,og,at,ag in pairs:
    print(f"seed {s}: train a7 signs {''.join('+' if x>0 else '-' for x in at)} gap {gap(ot[0])*100:.1f}->{gap(ot[-1])*100:.1f} | target {''.join('+' if x>0 else '-' for x in ag)} gap {gap(og[0])*100:.1f}->{gap(og[-1])*100:.1f} | eef dz train-target {np.round((ot[-1,51]-og[-1,51])*100,1)}cm")
```
HYPOTHESIS: the target lever's restoring torque makes the handle lag, so the hand ends up further forward/lower relative to the lever than in training; the policy reads that hand-vs-handle geometry as the start of the grasp/pull phase and regulates its fingers toward a more closed set-point, which costs the rear-finger hook, and the hand then slides off and the handle springs back.

At hq = 0.6 every target episode has fingers at 0.018-0.022 (training: 0.030-0.037) and the episodes that got past 1.4 rad are those whose hand still sat close to the lever (y +0.013-0.019, z −0.008 to −0.011), while the clear failures sat at y +0.025-0.034, z −0.014 to −0.019. The finger set-point is regulated by feedback (fingers closing → a7 negative), so a constant a7 bias only moves the equilibrium slightly; the set-point shift itself comes from the hand-offset cues. I will now test consistent counterfactual hand displacements (moving the eef up or toward the door by 1-2 cm in all three redundant fields door_to_eef, handle_to_eef, eef_pos simultaneously) on target turn states to see whether they restore the training-like gripper set-point and push, which would identify the hand-offset reading as the pathway to edit.

```python
def shift_eef(X, d):  # d = (dx,dy,dz) displacement of the eef in world
    X2=X.copy(); X2[:,7:10]-=d; X2[:,10:13]-=d; X2[:,49:52]+=d; return X2
print("target turn base:      a mean", ag.mean(0).round(2), " p(a7>0)", (ag[:,7]>0).mean().round(3))
for d in [(0,0,0.01),(0,0,0.02),(0,-0.01,0),(0,-0.02,0),(0,-0.01,0.01),(0,-0.015,0.01),(-0.01,0,0),(0.01,0,0)]:
    a2=policy_act(W,shift_eef(Xg,np.array(d))); print(f"eef shifted by {d}: a mean", a2.mean(0).round(2), " p(a7>0)", (a2[:,7]>0).mean().round(3))
# and with fingers open as well
X2=shift_eef(Xg,np.array((0,-0.015,0.01))); X2[:,60]=0.036; X2[:,61]=-0.03
a2=policy_act(W,X2); print("shift (0,-0.015,0.01) + fingers open:", a2.mean(0).round(2), (a2[:,7]>0).mean().round(3))
print("train turn reference:  ", at.mean(0).round(2), (at[:,7]>0).mean().round(3))
```
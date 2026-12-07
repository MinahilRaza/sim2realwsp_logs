HYPOTHESIS: The target handle resists turning and springs back; the policy, trained with a freely yielding handle that mechanically held the fingers open around it, issues sign-neutral gripper commands in contact, so in the target the fingers close, the handle is no longer caged between the finger pads, the eef is shoved toward the robot and slides off at ≈0.9 rad before the latch releases (and the hook needed for the pull is lost).

Unit 29 would open the fingers before the earliest touches (fingers ≥0.035 at first contact in 19/20 vs 12/20 episodes) but roughly doubles the systematic perturbation of the final approach (0.15–0.18 vs 0.08 mean arm-action change, starting ~8 steps earlier), and the recorded data show the straddle geometry is actually established around t≈55 in both environments (dy ≈ −0.022 with fingers ≥0.025), after which the target fingers close — exactly the window in which H4 already commands "open" at saturation in all 20 target episodes. I therefore keep H4 (the minimal edit) and do a last check that the landing/turn arm actions implied by open fingers are a stronger, not weaker, push in the target contact window, then record the decision in the notebook.

```python
# landing/turn window t=45..80 in target: push with recorded fingers vs fingers fully open (what H4 would produce physically)
X=Otg[:,45:81].reshape(-1,64).copy(); Xo=X.copy(); Xo[:,60]=0.039; Xo[:,61]=-0.039
p_rec=push(policy_act(W,X)); p_open=push(policy_act(W,Xo))
print('target t=45..80: push with recorded fingers %.2f -> fingers open %.2f ; train same window recorded push %.2f'%(p_rec.mean(), p_open.mean(), push(Atr[:20,45:81]).mean()))
a7_rec=policy_act(WH,X)[:,7]; print('H4 a7 in that window: mean %.2f, p(a7<0) %.2f'%(a7_rec.mean(), (a7_rec<0).mean()))
notes_add2 = """
## Runs 72-76: early-opening variant (unit 29) considered and rejected
- h1[29] = clean 'within 10 cm' detector (+0.97 far, -0.6 at 8-10 cm, +1.00 door open). H4+W2[7,29]+=0.2 (b2 comp.) opens fingers
  before first touch in 90-95% eps (H4: 60-75%) but doubles final-approach perturbation (mean |dA| 0.16-0.18 vs 0.08, peak 0.30 at t~35).
- Recorded data: straddle geometry (dy~-0.022, fingers>=0.025) is reached at t~55 in BOTH envs; failure develops afterwards as fingers close.
  H4 already gives a7=-1 at saturation in t=40-60 for all 20 target eps and p(a7<0)>=0.87 for the whole near phase -> keep minimal H4.
- Door opens TOWARD the robot (door y +0.085 m while opening): the policy pulls by hooking the door-side finger behind the handle,
  so the handle must be between the pads for the pull too -> finger caging is needed for both turn and pull.
- Final: H4 = W2[7,79]+=0.8, W2[7,65]+=0.3, b2[7]-=1.1 (saved in run 65, verified run 71, copy in /work/best_1).
"""
open('/work/notes.md','a').write(notes_add2); print(open('/work/notes.md').read()[-900:])
```
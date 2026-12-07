HYPOTHESIS: The 1.2x larger target pot raises the handle bar and rim by 2.8 cm and moves the bar 1.4 cm outward. The policy's velocity-driven, feedforward approach descends about 8 cm, as trained, regardless of handle height. With only about 5 cm of clearance in the target, the fingers land on the bar or rim before the gripper is over the bar.

Run 55 showed the recorded target arms that got stuck had less initial vertical clearance (mean 4.9 cm vs 5.7 cm for arms that did not), while the initial radial offset made no difference. So the fix should reduce or delay the descent rather than move the approach outward.

The network has no usable z-position feedback; the g_z response is tiny and wrong-signed. Any fix has to introduce how the descent depends on handle height. Before designing it, I need to know how the closed loop responds to an added upward command during the approach: does it settle to a bounded height offset, or does it integrate and keep rising? That decides whether an anticipation-style bias is controllable.

I'll test this in the model by adding a constant joint-space action along the pure "raise grip site" direction to each arm's output on training episodes, at several strengths. I'll also save my findings to notes now so they survive a restart.

```python
notes = """# Notes (context restarted at run 41; earlier runs 1-40 lost, no edit saved)
## Diagnosis (runs 41-55)
- Target pot is SCALED: body 1.2x (16.8 cm; half 0.084 vs 0.07), same handles. Pot centre z 0.884 vs 0.870;
  handle offset in pot frame (0,+-0.169,0.074) vs (0,+-0.155,0.060); handle sep 0.338 vs 0.310.
  => handle bar 2.8 cm higher in world, 1.4 cm farther out radially; pot rim 2.8 cm higher.
- Failures: grippers land on top of the bar (outer finger) or the rim, ~2 cm above bar centre, 4-9 cm radially inward,
  and stay stuck (fingers open). Stuck: target r0 60%, r1 35% vs train 10%/5%. Stuck arms have less initial clearance (z0 4.9 vs 5.7 cm).
- Policy has ~no z feedback: handle +2.8cm -> cmd z change ~0; arm +2.8cm -> ~+0.002 (wrong sign). eef_pos/joint pos weakly used.
  Approach commands dominated by joint vel/acc inputs (velocity-driven feedforward), then gripper_to_handle (xy feedback ok).
- Perception shift (perceive arm/handles 2.8cm lower via joint shift DQ) does NOT change modelled descent -> not a fix.
## Tools built (run 49-53): Panda DH FK (verified <0.4mm, L=0.2035), joint dyn model dq'=A dq + B*0.05a (R2 .8-.98),
  closed-loop approach model model_rollout (eef err ~1.6cm/arm at t=20 train). Use only for relative comparisons.
- Size cue linear in obs: mean(h0z,h1z)-pot_z = 0.060 train / 0.074 target (=> dz_bar = 2*(cue-0.06)).
"""
open('/work/notes.md','w').write(notes)
Jz = {0: np.linalg.pinv(jac6(QG[0],0)) @ np.array([0,0,1.0,0,0,0]), 1: np.linalg.pinv(jac6(QG[1],1)) @ np.array([0,0,1.0,0,0,0])}
def model_rollout_bias(W, D, ep, T, amp):
    pa = policy_act
    def pa2(W_, obs_):
        a = pa(W_, obs_).copy()
        a[...,0:7] = np.clip(a[...,0:7] + amp*Jz[0]/np.abs(Jz[0]).max(), -1, 1)
        a[...,8:15] = np.clip(a[...,8:15] + amp*Jz[1]/np.abs(Jz[1]).max(), -1, 1)
        return a
    globals()['policy_act'] = pa2
    try: out = model_rollout(W, D, ep, T=T)
    finally: globals()['policy_act'] = pa
    return out
for amp in [0.0, 0.1, 0.2, 0.4]:
    zs0=[]; zs1=[]
    for ep in range(10):
        trj,_ = model_rollout_bias(W, tr, ep, 70, amp)
        zs0.append(trj[:,56]-trj[0,56]); zs1.append(trj[:,106]-trj[0,106])
    z0m = np.mean(zs0,0); z1m = np.mean(zs1,0)
    print(f'amp {amp}: eef z change r0 at t=10,20,30,40,50,60,69:', z0m[[10,20,30,40,50,60,69]].round(3), '| r1', z1m[[10,20,30,40,50,60,69]].round(3))
```
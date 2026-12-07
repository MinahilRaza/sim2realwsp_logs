HYPOTHESIS: The policy infers the pull phase from a posture direction (eef tilt + joint 0/1/2 swivel) that co-varies with pulling in training; in the target, compliant/latent actuation drifts the posture ~9σ along that direction during the turn, so the policy enters pull mode (drops joint-1 effort) while the latch is still engaged.

The full projection restores a[1] = 0.99 at the stall but changes the release-phase actions a lot (training release MAE 0.24, target release MAE 0.46), which is dangerous because the pull after latch release must still work; the quaternion-part projection and the ×0.25 quaternion attenuation are milder (release MAE ≈ 0.1-0.2) and still give a[1] ≈ 0.6-0.86 at the stall. To decide, I need to see what the edited policies actually do in the release and open phases (does a[1] still drop to ~0.35 when the hinge opens, does it go negative once the door is open, i.e. does the pull survive) and in the approach phase, in both environments; I will print per-phase mean action vectors for the original and the candidate edits.

```python
cands = {
 'original': W,
 'quats x0.25': Wm,
 'proj quat-part': proj_W(W, post_cols, d_q, 1.0),
 'proj all 0.75': proj_W(W, post_cols, d_fail, 0.75),
 'proj all 1.0': proj_W(W, post_cols, d_fail, 1.0),
}
phases = ['approach', 'turn', 'release', 'open']
for nm, Wc in cands.items():
    print('==', nm)
    for k in phases:
        atr = policy_act(Wc, O_tr[pm_tr[k]]).mean(0); atg = policy_act(Wc, O_tg[pm_tg[k]]).mean(0)
        print(f'  {k:9s} train {atr.round(2)}   target {atg.round(2)}')
```
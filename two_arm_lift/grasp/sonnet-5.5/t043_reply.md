HYPOTHESIS: In the target environment robot0's finger actuator is weaker and about 1.8x slower, so the policy reads the slow closing velocity as "closing almost done" and lifts robot0's arm before the fingers clamp; this produces missed or off-centre grasps that later slip.

The mismatch comes entirely from observation clipping (clip_obs = 10), not from an error in the edit. It affects 55 of 50,000 training states (0.11%) and 16 of 10,000 target states (0.16%). In all of them a fast finger transient makes 1.8x the normalised velocity exceed 10. There the edited first layer sees up to 18 instead of a clipped 10. In the target these are mostly late, in lift/success states, with robot0 finger speeds around -0.074 m/s. That is well above the free-space cap of about 0.04 m/s, so they are contact snaps, which the 1.8 actuator ratio was never meant to describe. The real risk in such single-step spikes is that the edit flips a gripper command (a7 or a15) or jerks an arm while the pot is held. So this run compares edited and original actions on these states and on the step after each. Zero gripper sign flips and small arm changes in held states would mean the clip mismatch is harmless. Gripper flips would refute that and call for a smaller effective gain on the transients.

```python
for nm, d in [('train', tr), ('target', tg)]:
    O, xv, err, bad = res[nm]
    idx = np.where(bad)[0]
    nxt = idx + 1; nxt = nxt[(nxt % 500) != 0]          # following step, same episode
    for lab, ii in [('bad', idx), ('bad+1', nxt)]:
        aE = policy_act(We, O[ii]); a0 = policy_act(W, O[ii])
        flip7 = np.mean(np.sign(aE[:, 7]) != np.sign(a0[:, 7])); flip15 = np.mean(np.sign(aE[:, 15]) != np.sign(a0[:, 15]))
        dA = np.abs(aE - a0)
        print(f"{nm} {lab:6s} n={len(ii):3d}  a7 flips {flip7:.3f}  a15 flips {flip15:.3f}  "
              f"max|dA| arm0 {dA[:, :7].max():.3f} arm1 {dA[:, 8:15].max():.3f}  mean|dA| arm0 {dA[:, :7].mean():.3f}  "
              f"a7 orig/edit mean {a0[:,7].mean():+.2f}/{aE[:,7].mean():+.2f}")
    # held states specifically (lift phase true) among bad
    ph = d['phases'].reshape(-1, 6)
    hb = idx[ph[idx, 4]]
    if len(hb):
        aE = policy_act(We, O[hb]); a0 = policy_act(W, O[hb])
        print(f"   {nm} bad & lifted n={len(hb)}: a7 orig min {a0[:,7].min():+.2f} edit min {aE[:,7].min():+.2f}; a15 orig min {a0[:,15].min():+.2f} edit min {aE[:,15].min():+.2f}")
with open('/work/notes.md', 'a') as f:
    f.write("""- Run 42: mismatch only from obs clipping (clip_obs=10): edited net sees unclipped 1.8x qvel (up to 18) in 0.11% train / 0.16% target states,
  all fast finger transients (target mean r0 qvel -0.074 m/s > free-space cap 0.04 -> contact snaps). Run 43 checks gripper flips/arm jerks there.
""")
```
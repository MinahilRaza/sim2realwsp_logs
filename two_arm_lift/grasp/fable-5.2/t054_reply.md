HYPOTHESIS: In the target environment robot0's gripper closes at half speed, so the finger-velocity signal that holds robot0's arm at the handle while its fingers travel is half as strong; robot0's hand rises before its fingers have clamped handle0, giving high, missed or slipping grasps.

Run 53 is the most direct test so far, on real target states where robot0's fingers are travelling and its hand has not yet risen. The training reference for robot0's lift command is -17.0 mm/step (2% above +5). The original weights in the target give -7.8 (27%), and the edit gives -15.1 (8%). The edit keeps working when robot1 is already rising: -14.1 (0%) and -17.1 (2%), against -15.2 and -19.8 in training. By finger gap it tracks the training reference from 80 mm down to 35 mm, and it holds longer than training only in the last 10 mm before the clamp, which is appropriate because the clamp is twice as far away in time. Scale 2.5 matches the mean slightly better, but 2 is the measured speed ratio and I will not tune beyond it. What I have not yet checked on these real states is the rest of the action: robot0's horizontal command and both gripper commands. If the doubled reading made robot0 re-open or pushed its horizontal command well beyond the training reference, the edit would create a new problem. I expect the horizontal command to move towards the training reference and the gripper outputs to stay "close".

```python
base_tg, r1up_tg = cond_states(obs_tg, c0_tg, c1_tg, ph_tg, 0.015)
base_trm, r1up_tr = cond_states(obs_tr, c0_tr, c1_tr, ph_tr, 0.03)
Stg = obs_tg[base_tg]; Strn = obs_tr[base_trm]
def summarize(Wd, S):
    out_ = raw_out(Wd, S); c0x, c1x = cart_cmd(out_)
    return c0x.mean(0), c1x.mean(0), out_[:, 7], out_[:, 15]
print('states: robot0 at handle, fingers travelling, hand not yet risen.  train n=%d  target n=%d' % (len(Strn), len(Stg)))
for nm, Wd, S in [('train  orig (reference)', W, Strn), ('target orig', W, Stg), ('target A1.5', make_A(1.5), Stg), ('target A2', A2, Stg), ('target A2.5', A25, Stg), ('target A3', A3_, Stg), ('train  A2', A2, Strn)]:
    a, b, g0_, g1_ = summarize(Wd, S)
    print(f"{nm:24s} r0 cmd xyz {np.round(a, 1).tolist()}  r1 cmd xyz {np.round(b, 1).tolist()} | grip0 raw mean {g0_.mean():5.2f} frac>0 {np.mean(g0_ > 0):.3f} | grip1 raw mean {g1_.mean():5.2f} frac>0 {np.mean(g1_ > 0):.3f}")
# per-episode consistency in target: mean lift0 over these states per episode, orig vs A2
eT, tT = np.where(base_tg)
l0o = lift0_of(W, Stg); l0a = lift0_of(A2, Stg)
print('per target episode (seed: n, lift0 orig -> A2):')
print('  '.join(f"{seeds_tg[e]}: n={np.sum(eT == e)}, {l0o[eT == e].mean():.0f} -> {l0a[eT == e].mean():.0f}" for e in sorted(set(eT))))
# grip0 decisions on ALL target states: flips by phase
ga = raw_tg[..., 7]; gb = rawA2_tg[..., 7]
trav_all = (np.abs(obs_tg[..., 67]) > 0.015)
print('grip0 sign flips, all target states: %.4f ; among finger-travelling states (n=%d): %.4f (close->open %.4f, open->close %.4f)' % (np.mean(np.sign(ga) != np.sign(gb)), trav_all.sum(), np.mean(np.sign(ga[trav_all]) != np.sign(gb[trav_all])), np.mean((ga[trav_all] > 0) & (gb[trav_all] < 0)), np.mean((ga[trav_all] < 0) & (gb[trav_all] > 0))))
```
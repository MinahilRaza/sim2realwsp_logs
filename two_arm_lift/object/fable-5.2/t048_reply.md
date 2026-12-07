HYPOTHESIS: The target pot is larger (body half-size 0.084 vs 0.07 m), so its handles and rim sit about 2.8 cm higher and 1.4 cm further out; the policy's timed, saturated shoulder descent then lands the open gripper on the rim or bar top before it is horizontally aligned and stalls there, and its absolute hold height leaves a thinner lift margin.

Run 47 pinned down the stored component A: `W_A` is exactly `edit_shoulder_dir(W_orig, d_c2, mref_c2, gam0)` with gammas 3.26 (robot0) and 2.26 (robot1), and `W_AB` is B followed by A. The target table shows that in the failures usually one robot never grasps (grasp0 missing in 9 of 10 failures, grasp1 in 5), and several late successes grasp only after step 150 to 380, meaning the original policy sometimes escapes a stall very late. Now I test the recovery property directly on the recorded stalled states. For each target episode and robot I compute, in several time windows, the phase projection, the original shoulder pre-clip and the edited shoulder pre-clip under A alone and under A+B. If stalled robots get a negative edited shoulder command (lift-off) while robots that are grasping, lifting or holding are changed by less than about 0.2, the edit both prevents stalls and recovers from them. If stalled states show a projection near zero, there is no recovery and I must rely on prevention alone.

```python
PCA_tg = preclip_of(W_A, obs_tg).reshape(20, 500, 16); PCAB_tg = preclip_of(W_AB, obs_tg).reshape(20, 500, 16); PCB_tg = preclip_of(W_B, obs_tg).reshape(20, 500, 16)
phi_tg_ = (H1tg - mref_c2) @ d_c2
H1tg_B = Hf(obs_tg, W_B).reshape(20, 500, 256); phi_tg_B = (H1tg_B - mref_c2) @ d_c2
g_tg = tg['phases'][:, :, 2:4].astype(bool)    # grasp0, grasp1
wins2 = (('t15-30', slice(15, 31)), ('t31-60', slice(31, 61)), ('t61-150', slice(61, 151)), ('t151-499', slice(151, 500)))
print('per target episode, per robot: grasp share | phi (orig h1) | shoulder pre-clip orig -> A -> A+B   (medians per window)')
for e_ in range(20):
    for r in (0, 1):
        j = 8 * r + 1; line = f'seed {int(tg["seed"][e_]):2d} {"S" if succ_t[e_] else "F"} r{r}: '
        for nm, sl in wins2:
            line += f'[{nm} g {g_tg[e_, sl, r].mean():.1f} phi {np.median(phi_tg_[e_, sl]):+.2f}/{np.median(phi_tg_B[e_, sl]):+.2f} sh {np.median(PC_tg[e_, sl, j]):+.1f}>{np.median(PCA_tg[e_, sl, j]):+.1f}>{np.median(PCAB_tg[e_, sl, j]):+.1f}] '
        print(line)
```
HYPOTHESIS: The target environment corrupts only the pot-position measurement (constant +0.0099 m world-x bias plus iid ≈3 mm per-axis noise in pot_pos, handle0/1_xpos, gripper0/1_to_handle); the policy servos its grip sites to the biased handle positions, displacing the grasp points by about 1 cm (robot0 blocked above handle0, closing on nothing, or marginal grasps that slip), while the noise alone is nearly harmless.

Run 15 showed the saved edit keeps a clear advantage if conditions vary: for a true bias anywhere from 6 to 14 mm the systematic action error stays at 0.016 or below (original 0.023-0.054), and with doubled noise (6 mm) the edit is still better than the original in rms error and gripper sign flips. Lift durations in matched successful episodes are the same (38.3 vs 39.3 steps), so pot weight and grip strength are unchanged. One thing needs a closer look: the one-step joint model fitted on training data has somewhat larger residuals on the target (e.g. robot0 joint 1: 0.55 vs 0.37 mrad) and robot0's gripper closes a little slower on average. That could be a real actuation difference, or simply the different contact situations in the failed episodes (robot0 pushing against the handle for hundreds of steps). I will separate the two by evaluating the same model on target successes versus their training twins, on target failures, and on the untouched pre-contact window: equal residuals in successes and before contact would confirm there is no second difference.

```python
def resid(obs, act, r, C, mask=None):
    X, Y = design(obs, act, r)
    R = (Y - X @ C) ** 2
    if mask is not None: R = R[mask.reshape(-1)]
    return 1000 * np.sqrt(R.mean(0))
fail_tg = ~succ_tg
jm_arr = np.array(jm)
for r in (0, 1):
    Xt, Yt = design(obs_tr, act_tr, r); C, *_ = lstsq(Xt, Yt, rcond=None)
    print(f'robot{r} residual rms per joint (mrad):')
    print('   train twins of target successes ', np.round(resid(obs_tr[jm_arr[succ_tg]], act_tr[jm_arr[succ_tg]], r, C), 2))
    print('   target successes                ', np.round(resid(obs_tg[succ_tg], act_tg[succ_tg], r, C), 2))
    print('   train twins of target failures  ', np.round(resid(obs_tr[jm_arr[fail_tg]], act_tr[jm_arr[fail_tg]], r, C), 2))
    print('   target failures                 ', np.round(resid(obs_tg[fail_tg], act_tg[fail_tg], r, C), 2))
    # untouched pre-contact window (same steps in both)
    m = untouched[:, :-1]
    print('   pre-contact window: train twins ', np.round(resid(obs_tr[jm], act_tr[jm], r, C, m), 2))
    print('   pre-contact window: target      ', np.round(resid(obs_tg, act_tg, r, C, m), 2))

# gripper closing speed in the pre-contact / free situation only: first closing event of each episode
for r in (0, 1):
    for name, obs, act in (('train twins', obs_tr[jm], act_tr[jm]), ('target', obs_tg, act_tg)):
        f = (obs[:, :, sl(f'robot{r}_gripper_qpos')][..., 0] - obs[:, :, sl(f'robot{r}_gripper_qpos')][..., 1]).astype(np.float64)
        s = np.sign(act[:, :, r*8+7])
        sp = []
        for e in range(20):
            # first run of >=4 consecutive closing commands
            run = 0
            for t in range(499):
                run = run + 1 if s[e, t] > 0 else 0
                if run == 4:
                    sp.append((f[e, t+1] - f[e, t-3]) / 4); break
        print(f'robot{r} {name}: opening change per step over the first 4 consecutive closing commands: mean {1000*np.mean(sp):.2f} mm, sd {1000*np.std(sp):.2f} (n={len(sp)})')

# action-timing check: correlation of joint displacement with current vs previous action, pre-contact window
for name, obs, act in (('train twins', obs_tr[jm], act_tr[jm]), ('target', obs_tg, act_tg)):
    q = obs[:, :16, sl('robot0_joint_pos')].astype(np.float64); a = act[:, :16, :7].astype(np.float64)
    dq = q[:, 2:] - q[:, 1:-1]
    c_now = np.corrcoef(dq.ravel(), a[:, 1:-1].ravel())[0, 1]; c_prev = np.corrcoef(dq.ravel(), a[:, :-2].ravel())[0, 1]
    print(f'{name}: corr(dq_t, a_t) = {c_now:.3f}, corr(dq_t, a_t-1) = {c_prev:.3f}')
```
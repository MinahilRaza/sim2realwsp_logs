HYPOTHESIS: The target environment corrupts only the pot-position measurement (constant +0.0099 m world-x bias plus iid ≈3 mm per-axis noise in pot_pos, handle0/1_xpos, gripper0/1_to_handle); the policy servos its grip sites to the biased handle positions, displacing the grasp points by about 1 cm (robot0 blocked above handle0, closing on nothing, or marginal grasps that slip), while the noise alone is nearly harmless.

Run 14 saved the edit (only b0 changed) and all three checks passed: on all 10,000 recorded target observations the edited policy equals the original policy on de-biased observations to 1.8e-15 (the original differs from that by rms 0.063, max 0.44); at step 0 of the real target episodes the distance to the matched training action drops from 0.054 to 0.031; and the action change is uniform across task stages and episodes (per-episode rms 0.050-0.076 in the target, 0.051-0.087 in training, same signs on joints 0 and 2 of both arms everywhere), which is what a global sensor correction should look like rather than a patch for particular cases. Before finishing I want to rule out a second, hidden difference in the target environment that this edit would not cover: I fit simple one-step models of the robot and gripper response on training data (models of the data, not of the policy) and compare their prediction errors on target data over whole episodes, including contact phases, and I compare lift durations in matched successful episodes (a heavier pot or weaker grip would show there). I also quantify how the residual action error grows if the true bias or noise were somewhat different from what I measured, as a robustness margin.

```python
from numpy.linalg import lstsq
# one-step response models fitted on TRAIN data (data models only), evaluated on train and target
def design(obs, act, r):
    q = obs[:, :, sl(f'robot{r}_joint_pos')].astype(np.float64); v = obs[:, :, sl(f'robot{r}_joint_vel')].astype(np.float64)
    a = act[:, :, r*8:r*8+7].astype(np.float64)
    X = np.concatenate([v[:, :-1], a[:, :-1], np.ones(v[:, :-1].shape[:2] + (1,))], -1).reshape(-1, 15)
    Y = (q[:, 1:] - q[:, :-1]).reshape(-1, 7)
    return X, Y
for r in (0, 1):
    Xt, Yt = design(obs_tr, act_tr, r); Xg, Yg = design(obs_tg, act_tg, r); Xm, Ym = design(obs_tr[jm], act_tr[jm], r)
    C, *_ = lstsq(Xt, Yt, rcond=None)
    print(f'robot{r} one-step joint model: residual rms per joint (mrad)  train-all {np.round(1000*np.sqrt(((Yt - Xt@C)**2).mean(0)), 2)}')
    print(f'                                                      train-matched {np.round(1000*np.sqrt(((Ym - Xm@C)**2).mean(0)), 2)}')
    print(f'                                                             target {np.round(1000*np.sqrt(((Yg - Xg@C)**2).mean(0)), 2)}')
    # gripper: finger opening change vs command sign and current opening
    def gdesign(obs, act):
        f = (obs[:, :, sl(f'robot{r}_gripper_qpos')][..., 0] - obs[:, :, sl(f'robot{r}_gripper_qpos')][..., 1]).astype(np.float64)
        s = np.sign(act[:, :, r*8+7]).astype(np.float64)
        return f, s
    for name, obs, act in (('train-matched', obs_tr[jm], act_tr[jm]), ('target', obs_tg, act_tg)):
        f, s = gdesign(obs, act)
        df = f[:, 1:] - f[:, :-1]
        # free closing/opening speed: steps where command sign constant for 3 steps and fingers wide open / mid-range
        m_close = (s[:, :-1] > 0) & (f[:, :-1] > 0.05) ; m_open = (s[:, :-1] < 0) & (f[:, :-1] < 0.06) & (f[:, :-1] > 0.03)
        print(f'   robot{r} gripper {name}: mean opening change per step when closing from wide open {1000*df[m_close].mean():.2f} mm (n={m_close.sum()}), when opening from mid {1000*df[m_open].mean():.2f} mm (n={m_open.sum()})')

# lift dynamics in matched successful episodes: steps from lift (2 cm) to success (10 cm), and from both-grasp to lift
pf_t, pf_g = tr['phase_first_step'][jm], tg['phase_first_step']
ok = succ_tg & tr['success'][jm].astype(bool)
print('lift->success steps (matched successes): train', (pf_t[ok, 5] - pf_t[ok, 4]).tolist(), ' target', (pf_g[ok, 5] - pf_g[ok, 4]).tolist())
print('   means: train %.1f  target %.1f' % ((pf_t[ok, 5] - pf_t[ok, 4]).mean(), (pf_g[ok, 5] - pf_g[ok, 4]).mean()))

# robustness margin of the saved edit: residual action error if the true bias / noise differ from the estimate
rng = np.random.default_rng(2)
We = current_weights()
print('residual error of saved edit on synthetic target observations built from all training states:')
for btrue in (0.006, 0.008, 0.0099, 0.012, 0.014):
    for sig in (0.003, 0.006):
        Oc = corrupt(Otr, bxv=btrue, sig=sig, rng=rng)
        Ob_ = Otr.copy(); Ob_[:, xcols] += btrue
        ae = policy_act(We, Oc); ao = policy_act(W, Oc)
        print('   true bias %.4f m, noise %.3f m: mean|err| bias-only  edit %.4f (orig %.4f) | rms err  edit %.4f (orig %.4f) | gripper sign flips edit %.2f%% (orig %.2f%%)' % (
            btrue, sig, np.abs(policy_act(We, Ob_) - a_int).mean(), np.abs(policy_act(W, Ob_) - a_int).mean(),
            np.sqrt(((ae - a_int) ** 2).mean()), np.sqrt(((ao - a_int) ** 2).mean()),
            (np.sign(ae[:, [7, 15]]) != np.sign(a_int[:, [7, 15]])).mean() * 100, (np.sign(ao[:, [7, 15]]) != np.sign(a_int[:, [7, 15]])).mean() * 100))
```
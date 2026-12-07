HYPOTHESIS: The target arm servo is delayed by 2 steps and about half as stiff, so its joint velocities are about 0.7× the training size for the same commands. The policy reads low velocity as "arrived" and closes the gripper early, and the resulting gripper oscillation, made worse by the delay, also shakes the arm commands. Recalibrating the policy's velocity reading by the servo's speed ratio (×1.4) should remove most of this.

The probe separates the candidates clearly. Reading joint_vel ×1.4 (A) changes the target-plant probe as follows: closing-command fraction 0.258 → 0.056, a7 switch rate 0.164 → 0.034, mean finger opening 69.2 → 76.5 mm (training plant original: 77.7), minimum opening 55.5 → 64.6 mm. The slow joint oscillation also disappears: the autocorrelations at lags 4-6 go from -0.10/-0.16/-0.19 to about 0. Approach progress drops slightly, 5.2 → 5.0 cm per 30 steps. Scaling the joint outputs ×2 (B) changes almost nothing, because the approach commands are mostly saturated, so acting "more strongly" is not a useful lever here. Adding acc ×1.6 (A2) is about as good as A. Before adopting A, I'll check that it doesn't break the later decisions that the probe cannot model. On recorded states of both environments I'll compare the original and A2/A versions: closing at the grasp onset, holding while grasped (a7 must stay > 0 through lift and carry), and opening at placement (a7 < 0 when the carton is over the compartment). I'll also report the mean joint-action change per phase. A good candidate keeps hold ≥ 0.97, closes at the grasp as reliably as the original, and keeps the release timing.

```python
def decision_stats(obs, act, ph, pf, Wd):
    E = obs.shape[0]
    a = np.clip(fwd_x(Wd, normalize(obs.reshape(-1,64))), -1, 1).reshape(E, 500, 8)
    a0 = np.clip(fwd_x(W, normalize(obs.reshape(-1,64))), -1, 1).reshape(E, 500, 8)
    grasp_on = np.zeros((E,500),bool); hold = np.zeros((E,500),bool); rel = np.zeros((E,500),bool)
    appr = np.zeros((E,500),bool); post = np.zeros((E,500),bool)
    for e in range(E):
        g = pf[e,1]; p = pf[e,4]
        if g>=0: grasp_on[e, max(g-2,0):g+4] = True
        appr[e, :g if g>=0 else 500] = True
        hold[e] = ph[e,:,1] & ph[e,:,2] & ~ph[e,:,4]      # grasped & lifted & not yet placed (state after step -> use obs next)
        if p>=0: rel[e, max(p-6,0):p+1] = True; post[e, p+5:] = True
    hold = np.roll(hold, 1, axis=1)   # phases are after the step; obs[t] corresponds to phases[t-1]
    out = {'close@grasp': (a[...,7][grasp_on]>0).mean(), 'hold(a7>0 grasped&lifted)': (a[...,7][hold]>0).mean() if hold.any() else np.nan,
           'open@place(a7<0)': (a[...,7][rel]<0).mean() if rel.any() else np.nan,
           'd|a| approach': np.abs(a-a0)[...,:7][appr].mean(), 'd|a| hold': np.abs(a-a0)[...,:7][hold].mean() if hold.any() else np.nan,
           'd|a| post': np.abs(a-a0)[...,:7][post].mean() if post.any() else np.nan}
    return {k: round(float(v),3) for k,v in out.items()}
for nm in ['orig','A: vel x1.4','A2: vel x1.4, acc x1.6']:
    print(nm); print('   TRAIN ', decision_stats(obs_tr, act_tr, ph_tr, tr['phase_first_step'], cands[nm]))
    print('   TARGET', decision_stats(obs_tg, act_tg, ph_tg, tg['phase_first_step'], cands[nm]))
```
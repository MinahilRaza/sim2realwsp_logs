HYPOTHESIS: The target environment corrupts only the pot-position measurement (constant +0.0098 m world-x bias plus iid ≈3 mm per-axis noise in pot_pos, handle0/1_xpos, gripper0/1_to_handle); the bias shifts every joint command systematically (mean action shifts up to 0.18) so the grippers servo 1 cm off the handles and robot0 is blocked above handle0, whereas the noise only adds small zero-mean action jitter.

Run 8 showed that input clipping is essentially never active on the pot-related inputs, so compensating the bias through b0 is exact: the candidate reproduces the original policy on de-biased observations to 1.6e-15. At t=0, where the true state equals the training state, the candidate halves the distance to the training action (rms 0.054 → 0.031, the remainder being noise). On clean training states the +x bias produces systematic action shifts of 0.03-0.18 (largest on joints 0 and 2 of both arms, which is what moves the grippers sideways), while the 3 mm noise produces zero-mean changes of 0.02-0.10 rms against action standard deviations of 0.3-0.8. Next I do causal checks with several strengths: (a) on real target observations from the first steps, scan the compensation strength s (0 to 2 times the measured bias) and see where the edited policy's actions best match the matched training actions, which should be near s = 1 if the bias estimate and the pathway are right; (b) fit a local kinematic model from the data (joint change → gripper position change) and check that the action change produced by the edit moves robot0's and robot1's grip sites in −x by a consistent amount, as predicted for an aiming correction; (c) check how often noise flips the sign of a gripper command.

```python
open('/work/notes.md', 'a').write("""
## Run 6-8 findings
- Noise persists whole episode (implied iid std ~0.003 at t>=300). Bias persistence after contact not directly testable (grasp geometry loose).
- Mechanism (seeds 7,37,43 target): robot0 stops 2-3 cm ABOVE handle0 (g0z ~ -0.02..-0.03, in train -> 0), gripper stays open, stuck all episode;
  robot1 grasps alone and drags pot. => lateral aiming error blocks descent (finger on bar).
- Input clip inactive on pot cols. Candidate A: b0 -= W0[:, [0,7,10,13,16]] @ (0.0098/std) reproduces orig policy on de-biased obs to 1e-15.
- t=0 target obs: rms(action - train action) orig 0.054 -> A 0.031 (rest = noise).
- On clean train states: bias => systematic action shift 0.03-0.18 (joints 0,2 both arms); 3mm noise => zero-mean rms 0.02-0.10 (action std 0.3-0.8).
""")

# (a) strength scan on real target observations at early steps (true state ~ matched train state)
def cand(s, bxv=0.0098):
    Wc = {k: v.copy() for k, v in W.items()}
    Wc['b0'] = W['b0'] - s * (W['W0'][:, xcols] @ (bxv / std[xcols]))
    return Wc
strengths = [0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0]
print('(a) rms(act_s(target obs_t) - train act_t), matched seeds:')
for Tm in (1, 3, 6):
    res = []
    for s in strengths:
        a = policy_act(cand(s), obs_tg[:, :Tm].reshape(-1, 119)).reshape(20, Tm, 16)
        res.append(np.sqrt(((a - act_tr[jm][:, :Tm]) ** 2).mean()))
    print(f'   steps 0..{Tm-1}:', ' '.join(f's={s}: {r:.4f}' for s, r in zip(strengths, res)))
# state divergence in these steps (so comparison stays valid)
print('   max |q_target - q_train| at t=5:', np.abs(obs_tg[:, 5, 19:26] - obs_tr[jm][:, 5, 19:26]).max())

# (b) local kinematic model from training data: d(eef) = J d(q), fitted near a query configuration
Q = {r: obs_tr[:, :, sl(f'robot{r}_joint_pos')].astype(np.float64) for r in (0, 1)}
E = {r: obs_tr[:, :, sl(f'robot{r}_eef_pos')].astype(np.float64) for r in (0, 1)}
def local_J(r, q0, k=3000):
    Qf = Q[r].reshape(-1, 7); Ef = E[r].reshape(-1, 3)
    idx = np.argsort(((Qf - q0) ** 2).sum(1))[:k]
    A = np.c_[Qf[idx] - q0, np.ones(k)]
    coef, *_ = np.linalg.lstsq(A, Ef[idx], rcond=None)    # model of the data (kinematics), not of the policy
    resid = Ef[idx] - A @ coef
    return coef[:7].T, np.sqrt((resid ** 2).mean())
aO = policy_act(W, obs_tg.reshape(-1, 119)).reshape(20, 500, 16)
aA_all = policy_act(cand(1.0), obs_tg.reshape(-1, 119)).reshape(20, 500, 16)
print('(b) predicted grip-site displacement per step from the action change of edit A (0.05*J*(aA-aO)), mm:')
for ep, t in ((7, 25), (7, 35), (7, 100), (18, 30), (18, 100), (18, 300), (19, 30), (19, 200), (0, 25), (3, 25), (9, 25)):
    out = []
    for r in (0, 1):
        q0 = obs_tg[ep, t, sl(f'robot{r}_joint_pos')].astype(np.float64)
        J, rm = local_J(r, q0)
        da = (aA_all - aO)[ep, t, r*8:r*8+7]
        out.append((1000 * J @ (0.05 * da), rm))
    print(f'   seed {tg_seed[ep]:2d} t={t:3d}: robot0 d_eef {np.round(out[0][0], 2)} (fit rms {out[0][1]*1000:.1f} mm) | robot1 d_eef {np.round(out[1][0], 2)} (fit rms {out[1][1]*1000:.1f} mm)')

# (c) gripper sign flips caused by noise on clean training states
for d, nm in ((7, 'grip0'), (15, 'grip1')):
    flip = np.sign(an[:, d]) != np.sign(a0[:, d])
    print(f'(c) {nm}: sign flips from 3mm noise on train states: {flip.mean()*100:.2f}% of steps; from bias alone: {(np.sign(ab[:, d]) != np.sign(a0[:, d])).mean()*100:.2f}%')
```
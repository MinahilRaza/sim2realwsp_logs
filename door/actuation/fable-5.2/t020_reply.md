HYPOTHESIS: All 8 action channels are applied 2 steps late and the arm joints track with kp about 30 instead of 50, so unsaturated joint commands deliver 60% of their training force and the handle stalls near 1.09 rad for door rotations at one end of the range; the delay additionally pushes the policy's rate-feedback loops to the edge of instability (period about 8.7 steps), and the weak tracking is currently the only thing keeping them from being clearly unstable.

With the trivial integrator roots separated out, the linearised loop passes its validation. For the original policy in training the slow oscillatory root is 0.71-0.80 (stable) with a period-2 chatter root near 1 at the 90th percentile, as seen in the training recordings. In the target (delay 2, kp 30) the slow root is 0.94-0.96 in the median and at or above 1 in 12-29% of states, with a period of 8.7 steps, as seen in the target recordings. The two counterfactual plants are the key result: the gain change alone is very stable (0.73), while the delay with the training-strength plant is unstable in 86% of states (median 1.08). So restoring output strength by 50/30 without also dealing with the delayed feedback would make the oscillation clearly worse. Next I will write the candidate edits as actual weight sets (output gain s on the arm rows, velocity-reading scale gamma on the joint_vel input columns, and a position look-ahead tau built from the validated kinematics), find which feedback channel carries the unstable mode by removing each in turn, and compare the candidates on the slow root for approach and turn states.

```python
o_refpost = np.median(Oall[np.linalg.norm(Oall[:, 10:13], axis=1) < 0.05], axis=0)   # reference posture for the look-ahead linearisation
o_refpost = obs_from_q(o_refpost, o_refpost[14:21])
G_ref = obs_jac_q(o_refpost)       # d(obs)/d(q) at the reference posture (64 x 7)
VEL = np.arange(35, 42); ACC = np.arange(42, 49); muv = NORM['obs_mean']

def make_edit(s=1.0, gamma=1.0, tau=0.0, gamma_acc=1.0):
    Wd = {n: load_original(n).copy() for n in NAMES}
    W0o, b0o = load_original('W0'), load_original('b0')
    W0n, b0n = W0o.copy(), b0o.copy()
    # (1) position look-ahead: every joint-dependent channel k reads obs_k + tau * G[k, j] * v_j
    if tau != 0.0:
        for j in range(7):
            col = (W0o / sig[None, :]) @ G_ref[:, j]            # effect of a unit joint displacement on the pre-activations (256,)
            W0n[:, VEL[j]] += tau * col * sig[VEL[j]]
            b0n += tau * col * muv[VEL[j]]
    # (2) velocity reading scaled about zero velocity: network sees gamma * v
    if gamma != 1.0:
        for j in range(7):
            direct = W0o[:, VEL[j]]
            W0n[:, VEL[j]] += (gamma - 1.0) * direct
            b0n += (gamma - 1.0) * direct * muv[VEL[j]] / sig[VEL[j]]
    if gamma_acc != 1.0:
        for j in range(7):
            direct = W0o[:, ACC[j]]
            W0n[:, ACC[j]] += (gamma_acc - 1.0) * direct
            b0n += (gamma_acc - 1.0) * direct * muv[ACC[j]] / sig[ACC[j]]
    Wd['W0'], Wd['b0'] = W0n, b0n
    # (3) output gain on the 7 arm rows only
    W2n, b2n = load_original('W2').copy(), load_original('b2').copy()
    W2n[:7] *= s; b2n[:7] *= s
    Wd['W2'], Wd['b2'] = W2n, b2n
    for k in ('obs_mean', 'obs_var', 'epsilon', 'clip_obs'):
        if k in W: Wd[k] = W[k]
    return Wd
print('keys in weight dict:', list(W.keys()))
# sanity: identity edit reproduces the original; gamma edit equals feeding gamma*v
Wid = make_edit()
print('identity edit max diff:', np.abs(policy_forward(Wid, S_turn_tg)[-1] - policy_forward(W, S_turn_tg)[-1]).max())
Wg = make_edit(gamma=0.5); S2 = S_turn_tg.copy(); S2[:, 35:42] *= 0.5
print('gamma=0.5 edit vs original fed 0.5*v: max diff', np.abs(policy_forward(Wg, S_turn_tg)[-1] - policy_forward(W, S2)[-1]).max())
Wt = make_edit(tau=0.1); S3 = np.array([obs_from_q(o, o[14:21] + 0.1 * o[35:42]) for o in S_turn_tg])
d_la = policy_forward(Wt, S_turn_tg)[-1] - policy_forward(W, S3)[-1]; d_base = policy_forward(W, S_turn_tg)[-1] - policy_forward(W, S3)[-1]
print('look-ahead edit vs original fed exact FK(q+0.1v): rms diff %.3f (no edit: %.3f)' % (np.sqrt((d_la ** 2).mean()), np.sqrt((d_base ** 2).mean())))

# which feedback channel carries the slow oscillation in target? remove one channel's reading at a time
print('\nTARGET plant, delay 2, turn states: slow root when one feedback path is removed from the ORIGINAL policy')
print('  full                 :', summarize2(W, S_turn_tg, PL_TG, 2))
print('  no joint_vel reading :', summarize2(make_edit(gamma=0.0), S_turn_tg, PL_TG, 2))
print('  no joint_acc reading :', summarize2(make_edit(gamma_acc=0.0), S_turn_tg, PL_TG, 2))
print('  neither              :', summarize2(make_edit(gamma=0.0, gamma_acc=0.0), S_turn_tg, PL_TG, 2))
```
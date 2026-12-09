HYPOTHESIS: Two causes: (1) the robot's 0.2 s look-ahead sent at 10 Hz turns the policy's fast velocity-feedback dither into real arm motion and a limit cycle around the goal; (2) the policy leaves a standing fingertip offset of 0.03-0.07 m because it commands the body to close the last part of the reach and the body is frozen.

The clean forward-kinematics distances confirm the standing offset in training: the median final distance is 0.034 m, the 95th percentile is 0.053 m, and six rollouts exceed 0.05 m. Goals 1-3 settle at 0.039, 0.044 and 0.049 m, and goal 0 at 0.075 m. The offset direction tracks the unused body command: for low goals the fingertip stays 0.03-0.05 m above the goal while the policy commands full nose-down pitch (about +1.4 to +1.7) and a low body (height output about -1 to -2.3), and for high goals it stays below the goal with the opposite body command. So even with the oscillation removed, goal 3 would sit on the threshold and goal 0 would still fail. Next I will test whether the arm's hold point depends on the policy's own body commands in the action history: on recorded hold observations I will replace the body entries of the action history with the nominal command (pitch 0, roll 0, full height) and see whether the arm targets move the fingertip toward the goal. I will also compare the base observations between the two environments.

```python
print('obs[0:12] mean/std over valid steps')
for name, D, L in [('target', T, LT), ('train', R, LR)]:
    allo = np.concatenate([D['obs'][k][:int(L[k])] for k in range(len(L))])
    print(name, 'mean', allo[:, :12].mean(0).round(3)); print(name, 'std ', allo[:, :12].std(0).round(3))
    print(name, 'f1x q_rel mean/std', allo[:, b5+6].mean().round(4), allo[:, b5+6].std().round(4), ' f1x qd std', allo[:, b5+13].std().round(4))

CENTER = 0.5*(np.array([-2.618,-3.142,0.0,-2.793,-1.833,-2.880]) + np.array([3.142,0.524,3.142,2.793,1.833,2.880]))
HALF = 0.5*(np.array([3.142,0.524,3.142,2.793,1.833,2.880]) - np.array([-2.618,-3.142,0.0,-2.793,-1.833,-2.880]))

def body_hist_counterfactual(obs_seq, body_cmd=(0.0, 0.0, 1.0)):
    o2 = obs_seq.copy()
    for l in range(10):
        o2[:, 150 + 9*l + 6: 150 + 9*l + 9] = body_cmd
    return o2

def tip_shift(obs_seq, o2):
    """Change of the commanded fingertip position (FK of the joint targets) and its projection on the error direction."""
    a0 = np.clip(act_of(W, obs_seq)[:, :6], -1, 1); a1 = np.clip(act_of(W, o2)[:, :6], -1, 1)
    f1x = obs_seq[:, b5+6] + DEFQ[6]
    t0, _ = fk(np.c_[CENTER + a0*HALF, f1x]); t1, _ = fk(np.c_[CENTER + a1*HALF, f1x])
    err = obs_seq[:, b5+17:b5+20] / 5.0
    tgt = obs_seq[:, b5+14:b5+17]
    return (t1 - t0).mean(0), np.linalg.norm(tgt - t0, axis=1).mean(), np.linalg.norm(tgt - t1, axis=1).mean(), err.mean(0), (a1 - a0).mean(0)

print('\nBody entries of the action history set to nominal (0, 0, +1): shift of the commanded fingertip (m), open loop on recorded hold obs')
for name, D, L, ks in [('train', R, LR, [0, 1, 2, 3, 4, 5, 8, 9, 93]), ('target', T, LT, [0, 1, 2, 4, 5, 6])]:
    for k in ks:
        n = min(int(L[k]), 400); seq = D['obs'][k][n-100:n]
        sh, d0, d1, err, da = tip_shift(seq, body_hist_counterfactual(seq))
        print(f'{name} {k:3d} goal {np.round(D["goal"][k],2)} err(goal-tip) {np.round(err,3)} | cmd-tip shift {np.round(sh,3)} | dist goal to commanded tip {d0:.3f} -> {d1:.3f} | da {np.round(da,3)}')
```
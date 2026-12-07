HYPOTHESIS: The target pot is larger (body half-size 0.084 m vs 0.07 m; rim and handle bars 2.8 cm higher, handles 1.4 cm farther from the centre), while the policy's approach is a saturated joint motion toward a grasp posture referenced to the training handle height: the shoulder, which needs only about half its usual travel in the target, still runs at full speed, so the fingers reach bar-top height about 10 steps early with the gripper still about 5 cm inside the handle bar, land on the rim or a bar and stay pressed there; the absolute hold height additionally leaves little lift clearance.

The stretch idea is refuted as a way to fix the approach: with the exact stretched virtual observations the predicted clean-touchdown shares are 22% and 39% at full shoulder speed and 43-45% and 61-64% with the shoulder slowed, no better than without the stretch, so the horizontal placement is not simply a function of perceived height. Across all counterfactuals so far the consistent pattern is that the slower the shoulder, the better the touchdown, and that the coordinate shift helps robot0's radial alignment once the descent is slow (radial error at touchdown 15 mm instead of 33 mm at 0.35 speed). So the working picture is joint-space: every joint runs toward a grasp posture, the shoulder saturated, and in the target the shoulder's remaining travel is about half. I need to know how the shoulder's drive is produced before deciding how to slow it: which inputs it is sensitive to during the approach, and how the recorded training approach ends (what the shoulder command and height do between touchdown and grasp). I will compute the input sensitivity of the shoulder pre-clip output on approach states, and print the height, shoulder command and finger opening around touchdown in training.

```python
# 1) local sensitivity of shoulder pre-clip outputs to normalised inputs on approach states (train t=5..15), by finite differences of +-0.5 sigma
Xn = normalize(obs_tr[:, 5:16].reshape(-1, 119))
def fwd_norm(W, xn):
    h0 = np.tanh(xn @ W['W0'].T + W['b0']); h1 = np.tanh(h0 @ W['W1'].T + W['b1']); return h1 @ W['W2'].T + W['b2']
base_out = fwd_norm(W_orig, Xn)
sens = np.zeros((119, 16))
for i in range(119):
    xp = Xn.copy(); xp[:, i] += 0.5; xm = Xn.copy(); xm[:, i] -= 0.5
    sens[i] = (fwd_norm(W_orig, xp) - fwd_norm(W_orig, xm)).mean(0)        # change per 1 sigma
names119 = []
for k, v in F.items():
    for c in range(v.stop - v.start): names119.append(f'{k}[{c}]')
for r in (0, 1):
    j = 8*r + 1; order = np.argsort(-np.abs(sens[:, j]))[:14]
    print(f'robot{r} shoulder pre-clip (approach mean {base_out[:, j].mean():.2f}): most influential inputs (change per +1 sigma, sigma in raw units):')
    print('   ' + '; '.join(f'{names119[i]} {sens[i, j]:+.2f} (s={sd[i]:.3f})' for i in order))

# 2) what happens around touchdown/grasp in training: medians over episodes aligned on time
print('\ntrain medians: t, eef0 z, shoulder0 act, pre-clip, finger0 opening, grip0 cmd | eef1 z, shoulder1 act, pre-clip, finger1, grip1 cmd')
for t in (20, 24, 26, 28, 30, 32, 34, 36, 38, 40, 44, 48, 52, 60):
    print(f' {t:3d}  {np.median(obs_tr[:, t, 56]):.3f} {np.median(act_tr[:, t, 1]):+.2f} {np.median(pc_tr[:, t, 1]):+.2f} {np.median(obs_tr[:, t, 65]):.4f} {np.median(act_tr[:, t, 7]):+.2f} | {np.median(obs_tr[:, t, 106]):.3f} {np.median(act_tr[:, t, 9]):+.2f} {np.median(pc_tr[:, t, 9]):+.2f} {np.median(obs_tr[:, t, 115]):.4f} {np.median(act_tr[:, t, 15]):+.2f}')
# 3) joint travel home -> grasp posture in training, and the extra shift needed in the target (IK for D: 1.4 cm radially out, 2.8 cm up)
for r in (0, 1):
    gf = tr['phase_first_step'][:, 2 + r]; ok = gf > 0
    qg = obs_tr[np.where(ok)[0], gf[ok], F[f'robot{r}_joint_pos']]; q0 = obs_tr[ok, 0, F[f'robot{r}_joint_pos']]
    u = (obs_tr[ok, 0, 7:10] - obs_tr[ok, 0, 10:13]); u = u / np.linalg.norm(u, axis=-1, keepdims=True); u = u if r == 0 else -u
    D = DB * u + np.array([0, 0, 2 * DB]); dq = ik_shift(qg, r, D) - qg
    print(f'robot{r}: joint travel home->first grasp (train) mean {np.mean(qg - q0, 0).round(3)} std {np.std(qg - q0, 0).round(3)}; extra joint shift for target grasp posture mean {dq.mean(0).round(3)} std {dq.std(0).round(3)}')
```
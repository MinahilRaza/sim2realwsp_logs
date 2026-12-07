HYPOTHESIS: Robot0's joint controller has about half its damping in the target environment, so every unsaturated command yields about 1.8 times the joint speed and the speed decays more slowly; the grip site therefore slams onto handle0 before the policy's braking takes effect, and the missing damping is restored within the command range by a' = 0.86*a - 1.9*v on robot0's joints.

The per-joint check confirms the same constants on the four large joints with clean fits (joints 0, 2, 3, 5: s 0.85-0.87, c 1.83-2.03) and the cruise-speed ratio on joint 1 (0.158 to 0.287 rad/s, ratio 1.81; its regression is degenerate because its command is always saturated). The wrist joints differ: joint 4 gives s 0.90 and c 1.37, and joint 6 cruises at only 0.106 rad/s in training and 0.091 in the target, with poor linear fits (r2 0.94 and 0.78), so something other than controller damping limits it. The contribution scores show that the seven lowest units in each hidden layer carry under 1% of the total squared score, so fourteen units can be given to a damping pathway at small cost. Before fixing the constants for joints 4 and 6, I will look at joint 6 directly: its command and velocity traces over the first steps in matched episodes, a fit that allows for a friction-like offset depending on the direction of motion, and a full seven-joint fit that allows coupling between joints. If joint 6 turns out to be dominated by passive friction, with little change between environments, it should receive a smaller compensation than the large joints; if the coupled fit recovers the same damping loss, the uniform constants apply.

```python
# joint 6 traces in three matched episodes
for i in [0, 3, 8]:
    print('seed %d  a6 train :' % seeds_t[i], np.round(Ra[i, :14, 6], 2))
    print('         v6 train :', np.round(Ro[i, :15, 46], 3))
    print('         a6 target:', np.round(Ta[i, :14, 6], 2))
    print('         v6 target:', np.round(To[i, :15, 46], 3))

# fit with direction-dependent offset (Coulomb-like) per joint: v+ = alpha v + beta a + f * sign(v) + icpt
def fit_fric(obs, act, j, tmax=13):
    v = obs[:, :tmax, 40 + j].ravel(); a = act[:, :tmax, j].ravel(); vn = obs[:, 1:tmax + 1, 40 + j].ravel()
    X = np.stack([v, a, np.tanh(v / 0.01), np.ones_like(v)], 1)
    cf = np.linalg.lstsq(X, vn, rcond=None)[0]
    return cf, 1 - ((X @ cf - vn) ** 2).sum() / ((vn - vn.mean()) ** 2).sum()
print('joint | train alpha beta fric icpt r2 | target alpha beta fric icpt r2')
for j in [4, 5, 6]:
    ctr, r2a = fit_fric(tr['obs'], A_tr3, j); ctg, r2b = fit_fric(tg['obs'], A_tg3, j)
    print('  %d   | %.3f %.4f %+.4f %+.4f %.3f | %.3f %.4f %+.4f %+.4f %.3f' % (j, *ctr, r2a, *ctg, r2b))

# full coupled fit: v+ (7) = A v + B a + c, steps 0-13
def fit_full(obs, act, tmax=13):
    v = obs[:, :tmax, 40:47].reshape(-1, 7); a = act[:, :tmax, 0:7].reshape(-1, 7); vn = obs[:, 1:tmax + 1, 40:47].reshape(-1, 7)
    X = np.concatenate([v, a, np.ones((len(v), 1))], 1)
    cf = np.linalg.lstsq(X, vn, rcond=None)[0]
    r2 = 1 - ((X @ cf - vn) ** 2).sum(0) / ((vn - vn.mean(0)) ** 2).sum(0)
    return cf[:7].T, cf[7:14].T, cf[14], r2
A1, B1, c1, r21 = fit_full(tr['obs'], A_tr3); A2, B2, c2, r22 = fit_full(tg['obs'], A_tg3)
print('coupled fit r2 per joint: train', np.round(r21, 3), ' target', np.round(r22, 3))
print('train  diag A', np.round(np.diag(A1), 3), ' diag B', np.round(np.diag(B1), 4))
print('target diag A', np.round(np.diag(A2), 3), ' diag B', np.round(np.diag(B2), 4))
print('largest off-diagonal |A| train %.3f target %.3f ; |B| train %.4f target %.4f' % (np.abs(A1 - np.diag(np.diag(A1))).max(), np.abs(A2 - np.diag(np.diag(A2))).max(),
      np.abs(B1 - np.diag(np.diag(B1))).max(), np.abs(B2 - np.diag(np.diag(B2))).max()))
print('row 6 of A train:', np.round(A1[6], 3), ' target:', np.round(A2[6], 3))
print('row 6 of B train:', np.round(B1[6], 4), ' target:', np.round(B2[6], 4))
print('row 4 of A train:', np.round(A1[4], 3), ' target:', np.round(A2[4], 3))
print('implied per-joint s = B_jj/B2_jj:', np.round(np.diag(B1) / np.diag(B2), 3), ' c = (A2_jj - A_jj)/B2_jj:', np.round((np.diag(A2) - np.diag(A1)) / np.diag(B2), 2))

# joint 6 position range and whether it is near a limit (Panda joint 7 range is about +-2.9 rad: remembered value)
print('joint 6 position range train: %.2f..%.2f ; joint 5: %.2f..%.2f ; joint 3: %.2f..%.2f' % (tr['obs'][:, :, 25].min(), tr['obs'][:, :, 25].max(), tr['obs'][:, :, 24].min(), tr['obs'][:, :, 24].max(), tr['obs'][:, :, 22].min(), tr['obs'][:, :, 22].max()))
```
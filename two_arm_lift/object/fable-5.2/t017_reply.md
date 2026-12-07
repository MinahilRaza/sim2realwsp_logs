HYPOTHESIS: The target pot is larger (body half-size 0.084 m vs 0.07 m; rim and handle bars 2.8 cm higher, handles 1.4 cm farther from the centre), while the policy descends feed-forward along a path timed in absolute robot coordinates, so its open fingers reach the height of the rim and bar tops about 15 steps too early, before horizontal alignment is finished, land on top of the rim or a bar and stay pressed there; the absolute hold height also leaves too little lift clearance.

The culprit for the predictor drift is the gripper state: the fingers start half open (0.021 m) and open over the first 8 steps, and freezing them changes the arm actions by 0.15-0.37 rms, while the predicted acceleration field costs only 0.02-0.04 and the one-step joint prediction is accurate to 0.0002 rad. So the network's arm commands depend noticeably on finger position and velocity, and the predictor needs a finger model. From memory, robosuite's Panda gripper integrates only the sign of the gripper action into an internal command (a fixed increment per step, clipped) that sets the finger target; I will treat that as an assumption and test it on the recorded free-space steps by reconstructing the internal command from the action signs and fitting a short linear response of finger position and velocity to it. If the multi-step finger prediction matches the recording and the replayed approach then tracks the recorded path within a few millimetres, the predictor is validated.

```python
# Gripper model hypothesis: internal s in [-1,1], s += speed*sign(a) each step (clipped), finger target = 0.02*(1 - s); fingers follow with lag.
def grip_internal(acts, speed):
    s = np.zeros(acts.shape[0]); out = []
    for t in range(acts.shape[1]):
        s = np.clip(s + speed * np.sign(acts[:, t]), -1, 1); out.append(s.copy())
    return np.stack(out, 1)          # s after applying action t

best = None
for speed in (0.01, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.5, 1.0):
    tot = 0; coefs = {}
    for r in (0, 1):
        g = np.concatenate([obs_tr[:, :, 65 + 50*r], obs_tg[:, :, 65 + 50*r]]); gv = np.concatenate([obs_tr[:, :, 67 + 50*r], obs_tg[:, :, 67 + 50*r]])
        cmd = np.concatenate([act_tr[:, :, 8*r+7], act_tg[:, :, 8*r+7]])
        s = grip_internal(cmd, speed); tgt = 0.02 * (1 - s)
        T1 = 14
        X = np.stack([g[:, :T1].ravel(), gv[:, :T1].ravel(), tgt[:, :T1].ravel(), np.ones(g[:, :T1].size)], 1)
        c_p, *_ = np.linalg.lstsq(X, g[:, 1:T1+1].ravel(), rcond=None); c_v, *_ = np.linalg.lstsq(X, gv[:, 1:T1+1].ravel(), rcond=None)
        rp = np.sqrt(np.mean((X @ c_p - g[:, 1:T1+1].ravel())**2)); rv = np.sqrt(np.mean((X @ c_v - gv[:, 1:T1+1].ravel())**2))
        tot += rp; coefs[r] = (c_p, c_v, rp, rv)
    print(f'speed {speed}: residual qpos r0 {coefs[0][2]*1000:.3f} mm, r1 {coefs[1][2]*1000:.3f} mm; qvel r0 {coefs[0][3]:.4f}, r1 {coefs[1][3]:.4f}')
    if best is None or tot < best[0]: best = (tot, speed, coefs)
print('best speed', best[1])
GRIP = dict(speed=best[1], coefs=best[2])
for r in (0, 1): print(f'robot{r}: qpos coefs [g, gv, tgt, 1] {GRIP["coefs"][r][0]}, qvel coefs {GRIP["coefs"][r][1]}')
print('finger symmetry: max |qpos0 + qpos1| at t<14:', np.abs(obs_tr[:, :14, 65] + obs_tr[:, :14, 66]).max(), ' qvel:', np.abs(obs_tr[:, :14, 67] + obs_tr[:, :14, 68]).max())
print('rms qpos change per step t<14:', np.sqrt(np.mean((obs_tr[:, 1:15, 65] - obs_tr[:, :14, 65])**2)) * 1000, 'mm; rms qvel', np.sqrt(np.mean(obs_tr[:, :14, 67]**2)))
```
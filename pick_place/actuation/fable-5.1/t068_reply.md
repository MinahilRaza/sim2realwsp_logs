HYPOTHESIS: the policy reads the task phase and gripper timing from joint-velocity (and acceleration) patterns; the target's 2-step action delay and ~0.72× arm speed make these readings out-of-distribution, causing premature closes (toppling/corner grasps); the velocity rescale restores the readings, while isolated carry/release failures stem from configuration-based release rules applied after displaced grasps.

The release in ep 13 is triggered by the gripper orientation (eef_quat_site swap: +1.1/−1.9), i.e. the policy releases at a learned hand yaw, which in training corresponds to x≈0.08 (90th percentile 0.103, already marginal); in ep 13 the carton had been pushed 12 cm during the botched approach, so the same yaw threshold left x at 0.15 — a downstream consequence of the approach failure rather than a separate dynamics effect, and the cleaner approach under the edit should reduce it. Remaining open question: the acceleration channel (a7 sensitivity ≈1.7–2.0; target acc magnitudes ≈0.45× training). To decide whether it needs compensation, I mimic the target's reading on training states (acc columns ×0.5) and measure how the commit timing/height and P(close) at large d_z change: if low acc readings alone push the training policy towards premature closing, amplifying acc in the target is justified; if they delay closing (protective), I leave acc untouched.

```python
def commit_stats(W_,o,a,pf,n):
    rows=commit_table(o,a,pf,W_,range(n)); d=np.array([(r[3]-r[1]) for r in rows if r[1]>=0 and r[3]>=0]); dz1=np.array([r[4] for r in rows if r[3]>=0])
    return f'commit shift median {np.median(d):+.0f} (p10 {np.percentile(d,10):+.0f}, p90 {np.percentile(d,90):+.0f}), dz median {np.median(dz1):.3f}, frac dz>0.09 {np.mean(dz1>0.09):.2f}, no-commit {sum(r[3]<0 for r in rows)}'
print('mimic target acc on TRAIN states:')
for as_ in [1.0,0.7,0.5,0.3]:
    W_=scaled_W(1.0,as_); print(f' acc x{as_}: close curve', close_curve(tr['obs'],tr['phase_first_step'],W_), '|', commit_stats(W_,tr['obs'],tr['actions'],tr['phase_first_step'],100))
print('mimic target vel on TRAIN states (x0.72):', close_curve(tr['obs'],tr['phase_first_step'],scaled_W(0.72,1.0)), '|', commit_stats(scaled_W(0.72,1.0),tr['obs'],tr['actions'],tr['phase_first_step'],100))
print('both (vel x0.72, acc x0.5):', close_curve(tr['obs'],tr['phase_first_step'],scaled_W(0.72,0.5)), '|', commit_stats(scaled_W(0.72,0.5),tr['obs'],tr['actions'],tr['phase_first_step'],100))
print('\nTARGET states, candidate edits:')
for vs,as_ in [(1.39,1.0),(1.39,1.5),(1.39,2.0),(1.39,0.7)]:
    W_=scaled_W(vs,as_); print(f' vel x{vs} acc x{as_}: close curve', close_curve(tg['obs'],tg['phase_first_step'],W_), '|', commit_stats(W_,tg['obs'],tg['actions'],tg['phase_first_step'],20))
```
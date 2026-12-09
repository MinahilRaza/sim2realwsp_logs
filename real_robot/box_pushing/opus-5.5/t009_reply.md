HYPOTHESIS: The ±0.15 per-component velocity limit in the target controller (trained ±0.3) is the main known difference; other command-path or observation differences have not yet been excluded.

The progress comparison shows that target rollouts do not just run uniformly at half speed. The box covers 2.6-9.8 m of (smoothed) path for displacements under 1 m, versus about 0.8-2 m in training. So the box is pushed back and forth repeatedly instead of converging. That suggests a closed-loop problem, such as over- and undershooting or distorted motion, not only a slower one. Before attributing everything to the velocity cap, I will check that the observation pipeline is consistent in the target. Specifically: obs base_lin_vel vs measured lin_vel_b, obs arm_q_rel vs measured arm_q minus the push pose, last_action vs the previous raw output, and the step timing. I will also compare arm tracking (target vs measured joint position, lag) in both environments. If all of these match training-like behaviour, the velocity limit remains the only identified difference; any mismatch (delay, scaling, sign) would be an additional cause.

```python
push = np.array([0,-0.14,1.74,0,0.1,0])
k=5; p=P[k]; c=C[k]; o = arr(p,'obs',46)
lv = arr(c,'lin_vel_b',3); av = arr(c,'ang_vel_b',3); aq = arr(c,'arm_q',7); aqd = arr(c,'arm_qd',7)
raw = arr(p,'raw',8)
print('obs vs npz', np.nanmax(np.abs(o - tg['obs'][k,:len(o)])))
def lagcorr(a,b,maxlag=10):
    return [np.corrcoef(a[l:], b[:len(b)-l])[0,1].round(3) for l in range(maxlag)]
print('linvel obs-meas maxdiff', np.abs(o[:,0:3]-lv).max(0).round(3), 'lag corr', lagcorr(o[:,1], lv[:,1],4))
print('angvel', np.abs(o[:,3:6]-av).max(0).round(3))
print('armq', np.abs(o[:,9:14]-(aq[:,:5]-push[:5])).max(0).round(3))
print('armqd', np.abs(o[:,14:19]-aqd[:,:5]).max(0).round(3))
print('last_action', np.abs(o[1:,34:42]-raw[:-1]).max(0).round(4), np.abs(o[0,34:42]).round(3))
tt = p['t'].values; print('dt stats', np.diff(tt).mean().round(4), np.percentile(np.diff(tt),[1,50,99]).round(4))
st = c['sdk_sent_t'].values; upd = np.r_[True, np.diff(st)!=0]; print('sdk update fraction', upd.mean().round(3), 'sdk dt', np.diff(st[upd]).mean().round(4))
# arm tracking: target vs measured
tgt = arr(c,'arm_target_abs',6); ref = arr(c,'wrapper_out.arm_ref',7)
for j in range(5):
    e = tgt[:,j]-aq[:,j]
    print('joint',j,'|target-q| mean',np.abs(e).mean().round(3),'lag(best)', np.argmax([np.corrcoef(tgt[:len(tgt)-l,j], aq[l:,j])[0,1] for l in range(40)]))
```
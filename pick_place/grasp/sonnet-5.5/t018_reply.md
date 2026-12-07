HYPOTHESIS: The target gripper's fingers move ~2.5-3x slower (speed capped near 0.02 m/s per finger). The policy uses finger velocity as a brake ("fingers still moving, hold the arm"), so the slow target fingers give a weak brake signal. It lifts before contact and releases while moving, and the carton is freed too late.

Run 17 shows that both environments respond to the sign of the gripper command within one step, with a strong velocity (momentum) term. The flickering command acts as a duty cycle, and the target's response per step is smaller (sign coefficient -0.0005 vs -0.0015), consistent with a slower finger actuator. To decide whether rescaling what the policy reads from gripper_qvel is the right cause-level fix, I'll check how much the weak velocity reading alone produces the premature lift. In the 6 steps before grasp onset in training, I'll replace the recorded finger velocities with target-like values (divided by 2.5) and measure how the arm's vertical command (z proxy) and joint-1 action change. If target-like velocities make the arm lift clearly harder before contact, the velocity pathway is a causal part of the failure. In that case scaling the gripper_qvel input by ~2.5 should restore training-time behaviour in the target, and I'll check that k = 2.5 maps target finger-velocity distributions onto the training ones.

```python
rows=[]
for k in range(100):
    g=grasp_on[k]
    if g<8: continue
    for t in range(g-6,g+1):
        rows.append(tr['obs'][k,t])
Og=np.array(rows)
base=policy_act(W,Og)
for sc in [1.0, 1/1.5, 1/2.5, 0.0]:
    Oc=Og.copy(); Oc[:,62:64]*=sc; a=policy_act(W,Oc)
    print(f'train pre-contact (g-6..g) qvel x{sc:.2f}: mean zproxy {np.mean(zcmd(a))*1000:+.2f} mm/step, mean a1 {a[:,1].mean():+.2f}, mean a7 {a[:,7].mean():+.2f}')
print('finger0 qvel in that window: median', np.median(Og[:,62]).round(4), 'p10', np.percentile(Og[:,62],10).round(4))
# same window in target where grasp eventually happened or the lift onset: use steps where hand near carton (d<0.08) & gap 0.05-0.075 & a7>0
o=obs_t.reshape(-1,64); a_=act_t.reshape(-1,8)
d=np.linalg.norm(o[:,49:52]-o[:,7:10],axis=1); gap=o[:,60]-o[:,61]
m=(d<0.08)&(gap>0.05)&(gap<0.075)&(a_[:,7]>0)
print('target closing-near-carton states n', m.sum(), 'finger0 qvel median', np.median(o[m,62]).round(4), 'p10', np.percentile(o[m,62],10).round(4))
for k_ in [1,2,2.5,3]:
    a=policy_act(qvel_scaled_weights(k_), o[m]); print(f'  target k={k_}: mean zproxy {np.mean(zcmd(a))*1000:+.2f}  mean a1 {a[:,1].mean():+.2f}  mean a7 {a[:,7].mean():+.2f}')
```
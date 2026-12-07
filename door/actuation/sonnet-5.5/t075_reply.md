The robustness numbers are consistent and uniform. For the edited policy in the target dynamics, the response relative to the original policy in the training dynamics is 0.68–0.76 across all four phases, up from 0.61. It is identical across yaw bins (0.68 / 0.68 / 0.69), so the edit does not depend on a few episodes. Direction fidelity is 0.98 in every phase, so the commanded torque pattern is preserved and only its magnitude changes. The match stays below 1 because the policy is almost always saturated in at least one joint (only 9 of the 50,000 train frames are fully unsaturated), so the ±1 clip caps what any weight edit can recover. This is a physical limit, not a defect of the edit. The failing episodes' critical-frame speed rises 34–51% each (0.0047–0.0055 → 0.0067–0.0075), and j1 saturation goes from 0.04–0.41 to 0.76–0.93 of frames.

Before closing I want to know whether the remaining non-yaw failures (target ep 9, which also fails in train, and the other train failures 34, 49, 56 and 78) share a cause that the weights could fix. They are about 6% of episodes. I'll look at where those episodes end up: reach distance, handle angle, joint-limit margin and the final outputs.

```python
def describe(obs, e, label):
    o = obs[e]; P_ = np.asarray(policy_forward(Wo, o)[5]); d = np.linalg.norm(o[:,10:13],axis=1)
    t_reach = int(np.argmax(d<0.03)) if (d<0.03).any() else -1
    print(f'--- {label} ep {e}: yaw {yaw_of(o[0]):.3f}  t_reach {t_reach}  h_end {o[-1,13]:.2f} hinge_end {o[-1,6]:.3f} h_max {o[:,13].max():.2f}  d_end {d[-1]:.3f} d_min {d.min():.3f}@t{int(d.argmin())}')
    print('    q_end', np.round(o[-1,14:21],2), ' h2e_end', np.round(o[-1,10:13],3), ' |dq|_end %.3f' % np.abs(o[-30:,35:42]).mean())
    print('    pre-clip last100 mean', np.round(P_[-100:].mean(0),2), ' lim margin (hi) j5 %.2f j3 %.2f j1 %.2f' % (3.7525-o[-1,19], -0.0698-o[-1,17], 1.7628-o[-1,15]))
    for t in [0, 20, 40, 60, 100, 160, 250, 400]:
        print(f'     t={t:3d} d={d[t]:.3f} h={o[t,13]:+.2f} q={np.round(o[t,14:21],2)} pre={np.round(P_[t,:4],2)} grip_a={P_[t,7]:+.2f}')
describe(tg['obs'], 9, 'TARGET')
for e in [9, 34, 49, 56, 78]:
    describe(tr['obs'], e, 'TRAIN')
```
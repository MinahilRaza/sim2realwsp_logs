HYPOTHESIS: The target joint controller is about 0.55× as stiff with a 2-step action delay, so the policy's torque is roughly halved. Low-yaw doors then stall at the latch hump (h ≈ 1.0–1.15) because the pushes are too weak there, and a gain of about 1.75 on the joint outputs (lower on j4 and j6) restores them. Episodes that never reach the handle, such as ep 9, are a separate policy failure shared with training.

The robustness check showed uniform response matching across yaw bins (0.68–0.69), direction fidelity 0.98, and a 34–51% predicted handle-speed gain in every failing episode. The clip at ±1 caps what a weight edit can recover. I'm resending the diagnostic on the non-yaw failures that I did not run. It prints reach distance, handle angle, joint-limit margins and final outputs for target ep 9 and train eps 9, 34, 49, 56 and 78. If they share a cause that a safe edit could address, I will consider it. If they are policy-level failures that predate the environment change, I leave them alone.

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
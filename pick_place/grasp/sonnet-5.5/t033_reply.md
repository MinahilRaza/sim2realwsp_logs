HYPOTHESIS: The target gripper is ~2.5-3x slower and lags each command reversal. Because the policy reads the lagging finger state, the arm's final positioning also drifts (seed 10: carton 3.1 cm off-centre along gripper x at closure vs 1.2 cm in training), on top of the premature lift. Several timing and feedback mismatches combine, all from finger speed.

Run 32 shows that in seed 10 the gaps were nearly identical (0.058 at step 63 in both), but training made contact with the carton at x = -0.012 in the gripper frame. In the target it sat at -0.031, the edge of finger-pad overlap. The offset had already diverged at step 54 (-0.031 vs -0.021), during the approach, so the policy's approach positioning responds to the gripper state it reads. This points back at the input side: the policy sees finger readings it never saw in training, in particular velocities ~2.5x smaller. The cause-level reading fix, rescaling gripper_qvel by the speed ratio, deserves a proper evaluation beyond the lift. I'll measure what it changes on recorded target approach states (hand within 10 cm of the carton, before grasp):
- how many gripper-command signs flip relative to the recorded command (chatter);
- the change in arm actions, expressed as hand motion through J;
- how far the k = 2.5 qvel distribution moves toward the training distribution.

```python
o=obs_t.reshape(-1,64); a_rec=act_t.reshape(-1,8)
d_all=np.linalg.norm(o[:,49:52]-o[:,7:10],axis=1)
seg_t=phase_seg(tg['phases'],tg['phase_first_step']).reshape(-1)
m=(d_all<0.10)&(seg_t=='before_grasp')
print('target approach states n', m.sum())
for k_ in [1,2,2.5,3]:
    Wk=qvel_scaled_weights(k_); a=policy_act(Wk,o[m])
    flip=(np.sign(a[:,7])!=np.sign(a_rec[m][:,7])).mean()
    dm=((a[:,:7]-a_rec[m][:,:7])@J.T*1000)
    print(f'k={k_}: frac a7 sign differs from recorded {flip:.3f}, frac a7>0 {np.mean(a[:,7]>0):.2f}, mean|dhand| mm/step {np.abs(dm).mean(0).round(2)}')
# qvel distributions
gvt=(obs_t[:,:,62]-obs_t[:,:,63]).ravel(); gvr=(tr['obs'][:,:,62]-tr['obs'][:,:,63]).ravel()
for nm,v in [('train',gvr),('target',gvt),('target x2.5',gvt*2.5)]:
    print(nm,'gap vel percentiles 1,5,25,50,75,95,99:', np.percentile(v,[1,5,25,50,75,95,99]).round(3))
```
HYPOTHESIS: The target pot is about 20% larger and heavier, with handles 2.8 cm higher and 1.4 cm further out. Starting lower relative to the bar and further inward, the policy's approach brings the fingers down onto the rim or bar region about 5 cm inside the bar, where they jam or hover and never close on the handle.

The clearance proxy is only moderately predictive in the real target data. For robot0, a grasp happened in 36% of episodes with low clearance versus 78% otherwise; for robot1 the proxy is not predictive. The sample is also selected (10 successes, 10 failures). The "too low too early" story is therefore incomplete, and I need to see what the arms actually do in failed episodes. In seeds 3, 9 and 10, for example, robot0 never even gets within 5 cm of its handle in 500 steps. I'll print pot-frame gripper positions (out, side, up relative to the handle), gripper opening, pot displacement and tilt over time for the failed episodes. A gripper parked inward and above the bar with the pot pushed away would support the jam/hover story; wandering sideways would point instead to a different cause, such as lateral targeting error from the larger handle offset.

```python
fails = [e for e in range(20) if tg['success'][e]==0]
tsel = [0, 10, 20, 30, 45, 60, 100, 200, 499]
for e in fails:
    print(f"seed {int(tg['seed'][e])}  phases first: {tg['phase_first_step'][e]}")
    for r in (0,1):
        R_ = potframe(Otg[e], r)  # (500,3) out, side, up rel handle (m)
        g_ = Otg[e, :, sl('robot%d_gripper_qpos'%r)][:, 0]
        s_r = ' '.join(f"t{t}:({100*R_[t,0]:5.1f},{100*R_[t,1]:5.1f},{100*R_[t,2]:5.1f}|g{100*g_[t]:3.1f})" for t in tsel)
        print(f"  r{r} {s_r}")
    dp_ = 100*(Otg[e, :, :3] - Otg[e, 0, :3])
    print(f"  pot disp(cm) t60 {np.round(dp_[60],1)} t200 {np.round(dp_[200],1)} t499 {np.round(dp_[499],1)}  tilt499 {tilt_deg(Otg[e, 499:500])}")
```
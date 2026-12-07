HYPOTHESIS: The target environment delays every action by 2 control steps and uses a weaker joint tracking gain (kp about 30 instead of 50), so the arm has only 60% of its force; on strongly rotated doors the handle turn then stalls against the spring and latch friction while joint 1 keeps advancing and joints 2 and 3 are back-driven.

The timeline shows the stall is a force balance, not a geometric lock: training episode 14 passes through handle 1.13 / hinge 0.051 and goes on to open, while the target stalls at the same kind of state. In the stall, joints 2 and 3 are saturated at +1, joint 1 has drifted to 1.11 rad (training never exceeds about 0.87), and joint 1's command has dropped to -0.14. The counterfactuals show joint 1's command barely responds to handle angle (0.6 to 1.5 rad moves it by 0.13) or hinge angle. It depends on the whole arm posture: shifting q1, q2 or q3 by 0.1-0.3 rad each moves it by 0.05-0.15. So there is no single input that would restore the push, and once stalled only joint 0 has spare command.

I now want to see how the latch traverse differs between episodes that get through and those that do not. For every matched episode in both environments I will tabulate joint 1's position and the hinge angle when the handle crosses 0.9, 1.0, 1.1 and 1.2 rad, plus the mean commands on all 7 joints while the handle is between 0.9 and 1.2 rad. If successes cross with joint 1 still commanded near +1 and at lower q1 than failures, the binding quantity is handle progress per unit of joint 1 travel, which is what the saved edit targets. If successes and failures look alike there, I need a different lever.

```python
def cross(x, thr):
    idx = np.where(x >= thr)[0]
    return int(idx[0]) if len(idx) else -1

rows = []
print("ep  env S/F proxy  | t,q1,hinge at handle>=0.9 | >=1.0 | >=1.1 | >=1.2 | mean clipped a0..a6 while handle in [0.9,1.2) (first 60 steps of that window)")
for i in range(20):
    for env, O, A, sc in (("TGT", obs_t, act_t, suc_t[i]), ("TRN", obs_r, act_r, suc_tr20[i])):
        o, a = O[i], np.clip(A[i], -1, 1)
        hd = o[:, 13]; q1 = o[:, iq[1]]; hg = o[:, 6]
        proxy = o[0, 3] - o[0, 0]
        s = f"{i:2d}  {env} {'S' if sc else 'F'} {proxy:.4f} |"
        for thr in (0.9, 1.0, 1.1, 1.2):
            t = cross(hd, thr)
            s += (f" t{t:3d} q1 {q1[t]:.2f} hg {hg[t]:.3f} |" if t >= 0 else "   --  never  --     |")
        t0 = cross(hd, 0.9)
        if t0 >= 0:
            win = np.arange(t0, min(t0 + 60, 500))
            win = win[(hd[win] < 1.2)]
            s += " " + str(np.round(a[win, :7].mean(0), 2)) + f" n={len(win)}"
        print(s)
```
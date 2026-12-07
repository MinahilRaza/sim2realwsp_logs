HYPOTHESIS: the target pot body is scaled ~1.2 (rim/handles 2.8 cm higher, walls 1.4 cm further out); the policy's descent during the approach is essentially open-loop (not driven by the gripper-to-handle height; vertical gain ≈ 0), only its lateral motion servoes the handle, so with the bigger pot the gripper descends on its usual schedule and lands on the raised rim/handle loop before the lateral servo has brought it over the bar.

The local-gain measurement shows lateral gains of 0.25-0.5 (per step, per unit handle displacement) but a vertical gain of only ~0.00-0.03: the policy does not regulate its height from g2h_z during the approach. That means the descent is timed by other inputs (eef height, joint configuration, pot/handle absolute height), which I now need to identify: I will compute the sensitivity of the intended vertical eef motion to every observation channel (finite differences scaled to each channel's training std) in approach-phase observations and rank the channels. If the descent is driven by eef_z / joint positions (absolute height), then raising the perceived handle height alone cannot help, and the fix must either slow the descent (reduce the vertical "feed-forward") or speed up the lateral servo (raise the lateral gain) — both are gain edits I can test with the Jacobian model.

```python
std = np.sqrt(NORM['obs_var']+NORM['epsilon'])
def sens_up(o, robot, scale=0.2):
    base = intended_motion(o, act(o[None])[0], robot)
    S = np.zeros((119,3))
    for i in range(119):
        o2=o.copy(); o2[i]+=scale*std[i]
        S[i] = (intended_motion(o2, act(o2[None])[0], robot)-base)
    return S  # change in intended motion (m/step) for +0.2 std perturbation
rng=np.random.default_rng(2)
for robot in (0,1):
    Ss=[]
    for _ in range(40):
        e=rng.integers(0,100); t=rng.integers(8,30); Ss.append(sens_up(O_tr[e,t],robot))
    Ss=np.array(Ss); m = Ss.mean(0); mabs = np.abs(Ss).mean(0)
    order = np.argsort(-mabs[:,2])[:18]
    print(f'robot{robot}: channels most affecting intended UP motion (mean signed, mean|.| in mm per +0.2std):')
    for i in order: print(f'   {i:3d} {names[i]:26s} signed {m[i,2]*1000:+.2f} abs {mabs[i,2]*1000:.2f}   (inward {m[i,0]*1000:+.2f})')
```
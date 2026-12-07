HYPOTHESIS: in training the network gets an "efference copy" of its previous command from joint_acc (acc[t] ≈ 1.06·a[t-1] − 0.69·a[t-2], R² = 1.0). In the target that signal is a smaller, 3-step-late version (≈0.7·a[t-3]), so the policy's internal sense of "what I am doing" is wrong. Combined with the 2-step delay and the softer arm, the approach is slower, and the policy switches to lift while the gripper is still about 2.7 cm from the cube centre.

I'll look step by step at the grasp phase of episode 2 in both environments (distance, descent speed, finger, key arm actions) to see how the closing decision and the arm approach interact, and what the arm is doing when the policy flips to lift.

```python
def detail(e, t_tr, t_tg):
    print(f"ep {e}: step | dist  eef_z  dz/step  a7   finger  a1   a3   a5 |")
    for nm,O,A,rng in (("TRAIN",O_tr,A_tr,t_tr),("TARGET",O_tg,A_tg,t_tg)):
        print(nm)
        for t in rng:
            dz=O[e,t+1,47]-O[e,t,47] if t<499 else 0
            print(f" {t:4d} | {np.linalg.norm(O[e,t,7:10]):.3f} {O[e,t,47]:.3f} {dz*1000:+6.2f}mm {A[e,t,7]:+.2f} {O[e,t,56]:.4f} {A[e,t,1]:+.2f} {A[e,t,3]:+.2f} {A[e,t,5]:+.2f}")
detail(2, range(76,106,2), range(104,140,2))
```
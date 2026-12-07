HYPOTHESIS: robot0's joint controller is underdamped in the target (ζ≈0.6 vs ≈1.1, kp unchanged; robot1 unchanged); because joint targets are re-anchored to the current position every step, the under-damped arm runs ~1.8× faster under the policy's saturated commands (model: 0.30 vs 0.16 rad/s, as observed), overshoots and knocks/tilts the pot; the late drops (eps 8, 18) follow from the tilted, poorly grasped pot.

The late failures trace back to the same early overshoot (pot already tilted 10–17° when grasped), so the fix needs to act in the approach phase, where the policy's commands are largely saturated. In the discrete model the steady-state speed under a saturated command is 0.05|M10|/(1−M11−0.05|M10|c_tot): it reproduces the observed peak speeds (0.16 train, 0.30 target) and shows that matching this speed needs c≈2.5–3 on joints without learned damping, whereas matching the unsaturated velocity decay needs c≈1.3–1.9. I'll tabulate speed, decay and pulse displacement per joint for c∈{2, 2.5, 3} in the target (and the side effect in training) to choose a compromise; the choice should match both regimes within ~10%.

```python
def vss(zeta, c_tot):  # steady-state velocity under constant action a=1 with re-anchored targets
    M = M_of(50,zeta); return -0.05*M[1,0]/(1 - M[1,1] - 0.05*M[1,0]*c_tot)
print("joint | c0 | TRAIN(z=1.1,orig): vss vdecay disp | TARGET(z=0.6): c=0 | c=2 | c=2.5 | c=3   (vss, vdecay, disp)")
for j in range(7):
    s_tr = (vss(1.1,c0[j]), pulse_disp(1.1,c0[j])[1], pulse_disp(1.1,c0[j])[0])
    line = f"{j} | {c0[j]:.2f} | {s_tr[0]:.3f} {s_tr[1]:+.2f} {s_tr[2]:.4f} |"
    for c in [0,2,2.5,3]:
        s = (vss(0.6,c0[j]+c), pulse_disp(0.6,c0[j]+c)[1], pulse_disp(0.6,c0[j]+c)[0]); line += f" {s[0]:.3f} {s[1]:+.2f} {s[2]:.4f} |"
    print(line)
print("\nside effect in TRAIN env (z=1.1) of adding c: vss / vdecay")
for j in range(7):
    print(j, [ (round(vss(1.1,c0[j]+c),3), round(pulse_disp(1.1,c0[j]+c)[1],2)) for c in [0,2,2.5,3]])
# observed peak speeds for reference
print("observed mean peak |v0| over first 60 steps: train", np.abs(tr['obs'][:,:60,40:47]).max(axis=(1)).mean(0).round(2), " target", np.abs(tg['obs'][:,:60,40:47]).max(axis=1).mean(0).round(2))
```
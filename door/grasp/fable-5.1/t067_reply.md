HYPOTHESIS: in the target the lever pushes finger 1 to its open limit during the pull (the gripper cannot hold the lever laterally — weaker finger clamping or a more slippery/forceful lever), leaving the hand 2.5 cm off-centre with a one-sided grasp that slips; separate approach-phase failures (ep 5, 14) may share the cause (fingers fully open, hand sliding on the lever).

The lateral offset tracks finger 1's position (lat ≈ f1 − 0.016: the lever rests against finger 1's inner face while finger 2 closes freely), and at hz≈0.15–0.2 the lever slides laterally, pushing finger 1 to 0.040 in the target but only to ~0.035 (then recovering) in training. For the approach/turn failures I now compare ep 14 and ep 5 against their training twins in steps 30–130: finger positions, lateral offset, hand height relative to the lever and gripper commands, to see whether the same loss of finger clamping (fingers forced open / hand sliding on the lever) underlies them.

```python
for i in [14,5]:
    print(f"=== ep {i}: t | train lat f1 f2 dz hq a7 | target lat f1 f2 dz hq a7")
    for t in range(30,135,7):
        a=O_tr[i,t]; b=O_tg[i,t]
        print(f"{t:3d} | {LAT_tr[i,t]:+.3f} {a[60]:.3f} {-a[61]:.3f} {a[12]:+.3f} {a[13]:.2f} {A_tr[i,t,7]:+.2f} | {LAT_tg[i,t]:+.3f} {b[60]:.3f} {-b[61]:.3f} {b[12]:+.3f} {b[13]:.2f} {A_tg[i,t,7]:+.2f}")
```
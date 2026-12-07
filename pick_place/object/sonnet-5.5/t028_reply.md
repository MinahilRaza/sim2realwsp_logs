HYPOTHESIS: The target carton is about 3.8 cm shorter (same width and floor), and the policy's grasp programme (dive + close, with a learned hover height ~4.6 cm above the carton centre in seed 4) is calibrated to the training carton's top. On the shorter carton the fingers close on or above its tapered top. Success depends on chance re-closes after the hand sinks to ~3 cm above the centre.

The target episodes show a dithering gripper during the dive: the pre-activation flips sign every 2-4 steps (seed 9: 1.7, 0.6, 1.3, -1.1, 0.2, -1.2 …), and the fingers partly close and reopen. Success comes when the hand finally sinks to dz ≈ 0.03 and stops, after which the pre-activation jumps to 3-5 and the grip holds. In seed 4 the hand hovered for ~20 steps at dz ≈ 0.046 (z ≈ 0.91, carton untouched at first), pinched the top, lifted the carton slightly, released it and knocked it over. That hover suggests the policy may hold a carton-relative height set point after a failed first attempt. If that set point exists and reads the relative carton position, shifting the perceived carton reference down by 1.9 cm would move it to the correct grip height. That would be a cause-level, carton-referenced fix. To test it, I'll take seed 4's hover states (steps 106-122) and sweep the perceived carton height (relative and absolute together, as a world-z shift) to see whether intended vertical motion changes sign around the current height. That is, whether there is a set point and how strongly the policy holds it.

```python
i4 = list(seeds).index(4)
Xh = otg[i4,106:123]
a0,dp0 = intended(Xh)
print('hover intended dpz mm', np.round(1000*dp0[:,2],1))
print('hover g_pre', np.round(preout(Xh)[:,7],2))
for d in [-0.04,-0.03,-0.02,-0.01,0.0,0.01,0.02,0.03]:
    a1,dp1 = intended(shift_carton(Xh,d,'both')); g1=preout(shift_carton(Xh,d,'both'))[:,7]
    a2,dp2 = intended(shift_carton(Xh,d,'rel')); 
    print(f'carton shift {d:+.2f}: both dpz med {1000*np.median(dp1[:,2]):6.1f}  g {np.median(g1):5.2f} | rel-only dpz med {1000*np.median(dp2[:,2]):6.1f}')
```
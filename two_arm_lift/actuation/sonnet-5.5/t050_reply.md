HYPOTHESIS: The target robot0 joint impedance controller has about half the damping on joints 0–3 and 5, while wrist joints 4 and 6 lose less. Saturated reach commands then over‑speed the arm, robot0 overshoots its handle, and the grasp fails.

The per‑joint model shows that wrist‑specific gains make no meaningful difference: target deviation at step 39 is 19.1 mm vs 19.0 mm, with identical joint errors. I will therefore keep the uniform damping gain and record the wrist result as a checked alternative. The saved G1 weights reproduce the functional G1 closely (19.7 mm vs 19.0 mm at step 39) and cut the original's 78 mm deviation by about four times. The largest remaining per‑joint error is now joint 5: 26 mrad, against 10–13 for joints 0–1, and down from 59 in the original. My guess is that joint 5 has the same saturation problem as joint 1, where a linear damping term inside the clip cannot cap a command far above 1. To test that, I will measure the pre‑clip commands per joint during the reach in the training reference. If joint 5 is often well beyond |z| = 1 while joints 0 and 2–4 are not, a joint‑5 governor or row scale is justified. If not, the joint‑5 error has another cause, possibly coupling.

```python
Zref = preclip_batch(Worig, REF2_O)
for j in range(7):
    zz = Zref[:, :25, j]
    print('j%d reach 0-25: mean|z| %.2f frac|z|>1 %.2f frac|z|>2 %.2f | mean|v| train %.3f' % (j, np.abs(zz).mean(), (np.abs(zz)>1).mean(), (np.abs(zz)>2).mean(), np.abs(REF2_O[:, :25, 40+j]).mean()))
# also on recorded training data reach phase (steps 0-25) and all steps
Ztr_rec = preclip_batch(Worig, tr['obs'][:, :, :])
for j in range(7):
    zz = Ztr_rec[:, :25, j]; zl = Ztr_rec[:, 60:, j]
    print('rec j%d reach frac|z|>1 %.2f  later frac|z|>1 %.2f  mean|z| later %.2f' % (j, (np.abs(zz)>1).mean(), (np.abs(zl)>1).mean(), np.abs(zl).mean()))
SOg,_ = sim_pj(lambda o: policy_act(Wg1,o), O0_all, ZTG0, ZR1)
dq5 = SOg[:, :, 24] - REF2_O[:, :, 24]
print('G1 target model joint5 dq mean by step (mrad):', (dq5.mean(0)*1000)[::4].round(0))
print('joint5 v ref vs G1 (mean over eps, every 4 steps):'); print(REF2_O[:, ::4, 45].mean(0).round(3)); print(SOg[:, ::4, 45].mean(0).round(3))
```
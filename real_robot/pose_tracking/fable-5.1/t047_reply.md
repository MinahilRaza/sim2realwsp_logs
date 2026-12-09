HYPOTHESIS: cause (1) velocity-feedback instability through the policy's high-pass velocity readout and the SDK follower's lag (fixed by the 6-frame moving-average readout, B); cause (2) weak static error feedback leaving 3–7 cm offsets, mitigated by err5 ×1.5 (goal 0 remains out of reach because its error response goes into the clipped wrist roll)

B+e1.5 is robust in all adverse variants (latency 3, slow follower, unit velocity gain/phase shift, sim control with noise: 15/20 target, 23–24/25 training inits, no speed violations). I now compare its approach metrics with B (time to reach, overshoot, action smoothness) from the stored real-plant runs, run the full 120-situation real-plant evaluation for B+e1.5, and save it as candidate best_2 (keeping best_1 = B). Confirmation: approach metrics unchanged and ≥ 49/50 training-init successes; then I will decide which to submit, with the decision leaning to B+e1.5 because it adds ~1 cm of holding margin for the marginal goals.

```python
approach_metrics(res_B, 'B'); approach_metrics(res3['B+e1.5'], 'B+e1.5'); approach_metrics(res3['B+e1.3'], 'B+e1.3')
# save B+e1.5 into /work/edited (replacing B) and copy to best_2; keep best_1 = B
W0_Be15 = scale_err5(W0_B, 1.5)
save_edit('W0', W0_Be15.astype(load_original('W0').dtype))
if os.path.exists('/work/best_2'): shutil.rmtree('/work/best_2')
shutil.copytree('/work/edited', '/work/best_2')
print("edited:", edited(), " max|W0 - orig| =", np.abs(load('W0')-load_original('W0')).max(), " changed cols:", (np.abs(load('W0')-load_original('W0')).sum(0)>0).sum())
open('/work/notes.md','a').write("""
## Runs 42-46: robustness. A0.25/B/C0.5 all: real lat3 target 15/20 train 23/25; SIM control w/ noise: 15/20, 22/25 (= recorded). 
- B keeps 1 Hz velocity gain (tipv_z .56->.55) and cuts 4.6 Hz gain (.90->.32); A cuts both 4x; C cuts 4.6 Hz 5-6x.
- B+e1.5 (err5 cols x1.5 on top of B): real lat1: target 15/20, train 49/50; final d g1-3 .027/.033/.037 (B: .034/.042/.048); 90th pct train .035 (B .045).
  robust: lat3 23/25, dur0.3 23/25, vg1/ph2 24/25, SIM noise 24/25, no spd>0.2. e2.0 destabilized one sim case -> not used.
- SAVED B+e1.5 as /work/edited and /work/best_2 (best_1 = B alone). Goal 0 remains ~0.06 m short (wrist roll saturated at 2.88 rad; policy wants 3.57).
""")
```
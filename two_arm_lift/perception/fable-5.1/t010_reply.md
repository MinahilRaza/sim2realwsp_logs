HYPOTHESIS: the target environment adds a constant +1 cm world-x bias and ~3 mm white noise to the observed pot position (and derived fields); in the target robot0 closes its gripper 1–3 cm too high above the handle bar (the main grasp failure mode seen also in training), so the pads miss the bar and grasp0 fails.

The handle-frame analysis shows the grasp tolerance is mostly vertical: successful training closes have the grip site at z ≈ 0 ± 0.8 cm relative to the handle, failed closes at z ≈ +0.9 ± 1.4 cm (too high); along-bar offsets up to ±5 cm still grasp. In the target, robot0's failed closes are at z = +0.9 to +3.0 cm, i.e. systematically too high, and in five target episodes robot0 never even performs a clean close. I will now compare robot0's absolute eef height trajectory and the handle-relative height in target vs matched training episodes across all 20 pairs, and check NORM to see how large the bias and noise are in normalized units (a near-zero training variance on some pot field would make the noise explode after normalization). This tells me whether the height error comes from the biased/noisy inputs driving the arm's descent.

```python
print('NORM keys', list(NORM.keys()) if hasattr(NORM,'keys') else type(NORM))
mean = NORM['obs_mean'] if 'obs_mean' in NORM else None
var = NORM['obs_var']; eps = NORM['epsilon']; clip = NORM['clip_obs']
std = np.sqrt(var+eps)
print('clip_obs', clip, 'eps', eps)
for n in ['pot_pos','handle0_xpos','handle1_xpos','gripper0_to_handle0','gripper1_to_handle1','robot0_eef_pos','robot1_eef_pos']:
    sl=OBS_FIELDS[n]; print(f"{n:22s} mean {mean[sl].round(3)} std {std[sl].round(4)}  bias/std x {(0.01/std[sl][0]):.2f}  noise/std {(0.003/std[sl]).round(2)}")
# eef z trajectory robot0 and handle-relative
print('\nrobot0 eef z minus handle0 z (true) at steps 25..60, train vs target')
for k,s in enumerate(seeds):
    hz_tr = tr['obs'][s][0,9]
    ztr = tr['obs'][s][25:61:5,56]-hz_tr
    ztg = tg['obs'][k][25:61:5,56]-hz_tr
    print(f"seed {s:2d} succ {int(tg['success'][k])} train {ztr.round(3)}  target {ztg.round(3)}")
```
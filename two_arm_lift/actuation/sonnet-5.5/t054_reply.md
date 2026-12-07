HYPOTHESIS: The target robot0 joint impedance controller has about half the damping on joints 0–3 and 5, while wrist joints 4 and 6 lose less. The policy's saturated reach commands therefore over‑speed robot0, which overshoots its handle and pushes the pot.

The reach excess on joint 1 is spread across many layer‑1 units: the top 10 carry only 0.99 of the 3.26 excess and the top 40 carry 2.78. Every top unit also contributes, with the opposite sign and large variance, during hold. So a unit‑selective down‑weighting cannot remove the reach drive without also changing hold. I am dropping that alternative.

Before trading off joint‑1 reach correction against lift/hold fidelity, I need to know whether lift and hold are actually a problem in the target. I will compare the 10 successful target episodes with their matched training episodes: robot0 joint speeds and pot height/tilt during hold, and how the failures break down by phase. If the target successes hold the pot normally with the original policy, the hold phase tolerates the lower damping. In that case G1's weaker joint 1 in hold is a pure risk and I should move joint 1 back toward s1 = 0.851 outside the reach. If the successes also show hold jitter or droop, hold‑phase damping compensation is essential.

```python
lab = __import__('pandas').read_csv('/data/rollout_labels.csv')
print(lab[lab.file.str.contains('target')].to_string(index=False)[:2500])
pz_tr = tr['obs'][:, :, 2]; pz_tg = tg['obs'][:, :, 2]
for e_ in range(20):
    s_tg = tg['success'][e_]; s_tr = tr['success'][e_]
    sp_tr = np.linalg.norm(tr['obs'][e_, 150:, 40:47], axis=1); sp_tg = np.linalg.norm(tg['obs'][e_, 150:, 40:47], axis=1)
    sp1_tg = np.linalg.norm(tg['obs'][e_, 150:, 90:97], axis=1)
    print('ep %2d tg %d tr %d | potz-0.8 hold tr %.3f tg %.3f | r0 spd hold tr %.3f tg %.3f (90pct tg %.3f) | r1 spd tg %.3f | grasp0 frac hold tr %.2f tg %.2f' % (
        e_, s_tg, s_tr, np.median(pz_tr[e_,150:])-0.8, np.median(pz_tg[e_,150:])-0.8, np.median(sp_tr), np.median(sp_tg), np.percentile(sp_tg,90), np.median(sp1_tg),
        tr['phases'][e_,150:,2].mean(), tg['phases'][e_,150:,2].mean()))
```
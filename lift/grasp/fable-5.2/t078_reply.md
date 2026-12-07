HYPOTHESIS: the cube is about three times heavier in the target environment; it is clamped off-centre between asymmetric fingers (a configuration absent from training), and the policy's extrapolated responses to both the off-centre cube reading and the asymmetric finger readings press the hand down instead of lifting (stall and jams); the weight also loads the arm in every hold, and tipped cubes freeze the policy on an out-of-range tilt reading.

The grip concern does not materialise on the recorded states. Under the saved edit the integrated gripper command never falls below +0.8 in any lifted step of any target episode. In episode 1 the positive fraction of 0.5 is a strict every-other-step alternation, so the command toggles between 1.0 and 0.8 rather than drifting. Across all holds binned by tilt the edit does not weaken the closing command: at 15–25° tilt the positive fraction goes from 0.71 to 0.78. Episode 1 is the one case where the tilt reading had been holding the command at +1; I note this as a residual risk, since under the edited policy's own closed loop the alternation need not stay strict.

The per-episode view otherwise matches the design. The marginal holds (episodes 1 and 2) gain about 5 mm of predicted height; holds with a positive finger midpoint (episode 3) lose an accidental upward push and settle about 4 mm lower, at about 60 mm.

I will now close out: confirm that /work/edited equals /work/best_2 and is reproduced by the builder from the original weights, produce the final comparison table of the alternatives in both environments, and update the notes.

```python
Wfinal = current_weights()
Wb2 = {k: np.load(f'/work/best_2/{k}.npy') for k in ('W0', 'b0', 'W2', 'b2')}
Wrebuilt = build2({k: load_original(k) for k in ('W0', 'b0', 'W1', 'b1', 'W2', 'b2')})
print('edited():', edited())
print('/work/edited == /work/best_2:', all(np.array_equal(Wfinal[k], Wb2[k]) for k in Wb2), '| == rebuilt from originals:', all(np.allclose(Wfinal[k], Wrebuilt[k], atol=1e-12) for k in ('W0', 'b0', 'W1', 'b1', 'W2', 'b2')))
print('W1, b1 untouched:', np.array_equal(Wfinal['W1'], load_original('W1')), np.array_equal(Wfinal['b1'], load_original('b1')), '| all finite:', all(np.isfinite(Wfinal[k]).all() for k in Wfinal))

alts = {'original': W,
        'A: load feed-forward only (F2)': build2(W, alpha=0.0, sym=0.0, tilt_scale=1.0, m=1.0),
        'B: a1 output-row projection (F1)': WF1,
        'C: finger-midpoint + symmetric fingers (G1+S1)': build2(W, tilt_scale=1.0, m=0.0),
        'D: tilt removal only (E1)': build2(W, alpha=0.0, sym=0.0, tilt_scale=0.0, m=0.0),
        'C+D': build2(W, m=0.0),
        'submitted: C+D+A': Wfinal}
rs2 = np.random.RandomState(7)
idx_tr = np.argwhere(mtr); idx_tg = np.argwhere(mtg)
Htr = To[idx_tr[rs2.choice(len(idx_tr), 500, replace=False)][:, 0], idx_tr[rs2.choice(len(idx_tr), 500, replace=False)][:, 1]]
sel = idx_tr[rs2.choice(len(idx_tr), 500, replace=False)]; Htr = To[sel[:, 0], sel[:, 1]]
sel = idx_tg[rs2.choice(len(idx_tg), 500, replace=False)]; Htg = Go[sel[:, 0], sel[:, 1]]
aTrB = policy_act(W, To.reshape(-1, 60)); aTgB = policy_act(W, Go.reshape(-1, 60))
pre = np.zeros((100, 500), bool); pre[:, :78] = True; pre = pre.reshape(-1)
rows = []
for nm, Wx in alts.items():
    r = {'fix': nm}
    r['stall drive'] = drive_and_grip(Wx, classes['ep6 stall'])[0].mean()
    r['stall settles mm'] = (st[:, 2].mean() - 0.8) * 1000 + stable_eq(curve(Wx, st), LOAD_TG)
    r['jam16 drive'] = drive_and_grip(Wx, classes['ep16 jam'])[0].mean()
    r['jam18 drive'] = drive_and_grip(Wx, classes['ep18 jam'])[0].mean()
    r['frozen |arm a|'] = np.abs(policy_act(Wx, frozen_states)[:, :7]).mean()
    r['target hold shift mm'] = stable_eq(curve(Wx, Htg), LOAD_TG)
    r['train hold shift mm'] = stable_eq(curve(Wx, Htr), LOAD_TR)
    aT = policy_act(Wx, To.reshape(-1, 60))
    r['train pre-contact |da|'] = np.abs(aT - aTrB)[pre].mean()
    r['train post-contact |da|'] = np.abs(aT - aTrB)[~pre][:, :7].mean()
    r['target post-contact |da|'] = np.abs(policy_act(Wx, Go.reshape(-1, 60)) - aTgB).reshape(20, 500, 8)[:, 78:, :7].mean()
    rows.append(r)
tab = pd.DataFrame(rows).set_index('fix')
print(tab.round(3).to_string())
tab.to_csv('/work/alternatives.csv')
open('/work/notes.md', 'a').write(r"""
## Runs 75-78: checks on the saved edit (best_2 = submitted)
- OOD scan of closed-hand observations: no further out-of-range reading beyond finger midpoint / y offset / tilt.
- Feed-forward routing: unit 125, unit 191, both, plain bias all give the same closed-hand drives (+-0.003); plain bias leaks into approach (+0.004) -> keep unit 125.
- Per target episode (closed-hand steps): clean holds get +1..+5 mm predicted height (ep1 +4.6, ep2 +5.0); ep3 (finger midpoint +5.6 mm) loses accidental up-push: -3.8 mm (still ~60 mm).
- Grip: integrated gripper command stays >= 0.8 in every lifted target step under the edit. ep1: a7>0 fraction 0.83 -> 0.53 (strict alternation, c toggles 1.0/0.8) because tilt reading
  used to hold a7 at +1 for tilt >12 deg; over all holds at 15-25 deg tilt a7>0 goes 0.71 -> 0.78. Residual risk noted.
- Not addressed: corner-pinch drops on diagonal cubes (ep0, ep8); early closing when the hand is stopped by the heavy cube (velocity/acc reading); sideways misalignment at descent.
- Comparison table saved in /work/alternatives.csv.
- FINAL = /work/edited == /work/best_2 == build2(original). Runs that computed/saved it: 46 (kinematics, sd/mu), 66 (C_LOAD via build), 73 (build2), 74 (save).
""")
```
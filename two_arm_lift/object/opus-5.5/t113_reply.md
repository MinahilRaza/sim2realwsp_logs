HYPOTHESIS: The target pot is about 20% larger and heavier, with a higher rim and handles further out. The policy's approach lands the open fingers on the rim inside the bar and presses down; the heavy pot does not slide, so the gripper parks. The hold set point, tuned to the smaller pot, also leaves the pot only marginally above 10 cm.

With 61 steady target hold starts, the original is stable (-0.5 cm after 5 s). E1 alone raises the held pot by about 0.9 cm over the first 1.5-3 s but then sags back (+0.27 cm at 5 s). WG4 behaves similarly but ends with a downward drift (-0.018 cm/step) and a larger robot0-robot1 height difference (-3.0 cm). The training holds are clean: E1 +2.3 cm, WG4 +1.9 cm, both stable. The WG4-specific drift in the target suggests the gate fires in some target hold states. These are loosely held successful holds where the contact flags flicker, so they were missing from my "grasped" check.

A lifted pot can never be the rim-stall situation, so the gate should be off whenever the pot is clearly off the table. A single shared unit testing pot height below 0.905 m (more than 2 cm lift in the target, 3.5 cm in training) would do this. It has no effect in the approach-phase surrogate, where the pot never lifts. First I'll confirm the gate actually fires in these hold states and during the hold rollouts.

```python
O0h_tg = hold_starts2(Otg, tg); O0h_tr = hold_starts2(Otr, tr)
for nm_, O0h in [('TARGET', O0h_tg), ('TRAIN', O0h_tr)]:
    print(nm_, 'pot_z in hold starts p1/p50', np.round(np.percentile(O0h[:, 2], [1, 50]), 3),
          '| ideal gate on frac r0/r1', [round(float(np.mean(gate_band_spec4[0](O0h, r) > 0.5)), 3) for r in (0,1)])
# gate activity in all recorded steps where pot is lifted > 2 cm (any phase)
for nm_, Oarr in [('TARGET', Otg), ('TRAIN', Otr)]:
    Of_ = Oarr.reshape(-1, 119); lifted_ = Of_[:, 2] > Oarr[0, 0, 2] + 0.02
    print(nm_, 'lifted steps', int(lifted_.sum()), 'gate on frac r0/r1', [round(float(np.mean(gate_band_spec4[0](Of_[lifted_], r) > 0.5)), 4) for r in (0,1)],
          '| pot_z max when not lifted', np.round(Of_[~lifted_, 2].max(), 3))
# which target episodes / arms
Of_ = Otg.reshape(-1, 119); lifted_ = Of_[:, 2] > Otg[0, 0, 2] + 0.02
for r in (0,1):
    on_ = (gate_band_spec4[0](Of_, r) > 0.5) & lifted_
    eps_ = np.unique(np.repeat(np.arange(20), 500)[on_])
    print(f"r{r} lifted & gate-on target seeds:", tg['seed'][eps_].tolist(), 'steps', int(on_.sum()))
```
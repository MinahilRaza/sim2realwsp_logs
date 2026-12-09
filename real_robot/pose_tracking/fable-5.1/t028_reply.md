HYPOTHESIS: the 4.6 Hz limit cycle is a velocity-feedback instability of the policy's high-pass velocity readout with the SDK follower's extra phase lag; my sim-plant surrogate currently disagrees with the recorded training outcomes (8/25), so one of its ingredients (filtered-goal delay, tracking time constant, velocity derivation) misrepresents the simulator and must be fixed before it can serve as a control

The sim-plant surrogate is too unstable compared with the real simulator (e.g. training r0 was calm with 0.09 m/s but the surrogate oscillates at 0.3–0.6 m/s), so I test which ingredient causes this: the 2-step delay of the filtered goal, the tracking time constant (0.02 vs 0.04 s or exact tracking), and velocity computed as a finite difference (the recorded sim velocities are smoother). I run the sim surrogate on a set of training initial states with these variants and count agreement with the recorded successes. Confirmation: one variant agrees with ≥ 20/25 recorded outcomes and reproduces the calm final speeds, which I then adopt as the sim control; if none does, the surrogate is only usable as a qualitative real-plant stability indicator.

```python
def agreement(variant_kwargs, idxs=range(0,100,4), verbose=False):
    agree=0; spd=[]; ds=[]
    for e in idxs:
        o0,q0,qd0,ri,gb = train_init(e)
        r = run_loop(W, o0,q0,qd0,ri,gb, plant='sim', **variant_kwargs)
        agree += int(r['success'] == bool(tr['success'][e])); spd.append(r['spd'][-50:].mean()); ds.append(r['dist'][-50:].mean())
        if verbose: print(e, tr['success'][e], summarize(r))
    return agree, np.mean(spd), np.median(ds)
for kw in [dict(sim_delay=2, sim_tau=0.02), dict(sim_delay=0, sim_tau=0.02), dict(sim_delay=2, sim_tau=0.0), dict(sim_delay=2, sim_tau=0.04),
           dict(sim_delay=2, sim_tau=0.02, vel_gain=1.0), dict(sim_delay=1, sim_tau=0.02), dict(sim_delay=2, sim_tau=0.02, hold_gate=False)]:
    a, s, d = agreement(kw)
    print(kw, f"agree {a}/25, mean final speed {s:.2f}, median final dist {d:.3f}")
# recorded training: mean final speed & dist
sp=[]; dd=[]
for e in range(0,100,4):
    o=tr['obs'][e,350:400]; sp.append(np.linalg.norm(o[:,OBS_FIELDS['hist5_tip_vel']],axis=1).mean()); dd.append(np.linalg.norm(o[:,OBS_FIELDS['hist5_err5']],axis=1).mean()/5)
print("recorded training: mean final speed %.2f, median final dist %.3f" % (np.mean(sp), np.median(dd)))
```
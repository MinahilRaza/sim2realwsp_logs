HYPOTHESIS: The policy reads the gripper's state almost entirely from finger 1; with the target's weak fingers, finger 0 (the one that meets and carries the handle) behaves differently from finger 1: on entry it stalls or is pinned against the handle face while finger 1 opens, so the policy thinks the gripper is open and keeps pushing forward, which holds the weak finger by friction; in the pull it is forced fully open while finger 1 closes on nothing, so the policy thinks the grasp is empty and pulls 20-30% less.

The candidate is saved and passes the stated checks: the re-read part is exactly neutral on symmetric fingers, the push in the stuck target states goes from +31.6 to -8.8 mm/step with a[7] firmly at open, the target hold pull rises from 87.7 to 111.9 (training 98.6 to 108.2), and the detector is zero throughout pull and hold in both environments while firing in the same lag episodes as before. One number needs explaining: on the synthetic symmetric-finger states the full edit differs from the original by up to 0.44. I suspect this is the detector leaking when the handle angle is negative (the handle pushed the wrong way, down to -0.43 in some stuck training episodes), because the handle term then raises the detector's input. I will verify that on the real recorded states, find where the largest deviations with the detector nominally off occur, and write the notes file with the findings and the current best edit.

```python
Wcur = current_weights()
gate_c = lambda S: 0.5*(1+policy_forward(Wcur,S)[2][:,UNIT_F])
W1p32 = {k: v for k, v in W1p.items()}
for name,O in [('train',To),('target',Go)]:
    S = O.reshape(-1,64); g = gate_c(S)
    a_p1 = np.clip(a_out(W1p32,S),-1,1); a_f = np.clip(a_out(Wcur,S),-1,1)
    dev = np.abs(a_f-a_p1).max(1)
    print(f'{name}: deviation of full edit from re-read-only: detector<0.02: n={np.sum(g<0.02)} mean {dev[g<0.02].mean():.4f} q99 {np.quantile(dev[g<0.02],0.99):.3f} max {dev[g<0.02].max():.3f} | 0.02-0.2: n={np.sum((g>=0.02)&(g<0.2))} mean {dev[(g>=0.02)&(g<0.2)].mean():.3f} | >0.2: n={np.sum(g>=0.2)} mean {dev[g>=0.2].mean():.3f}')
    # where does the detector exceed 0.02 with small lag (<2 mm)? -> leak from negative handle angle
    lag = -(S[:,60]+S[:,61]); leak = (g>0.02)&(lag<0.002)
    print(f'   leak states (detector>0.02 with lag<2mm): n={leak.sum()} ; handle angle there: mean {S[leak,13].mean() if leak.sum() else np.nan:.3f} max detector {g[leak].max() if leak.sum() else np.nan:.2f}; episodes {np.unique(np.where(leak.reshape(O.shape[0],500))[0]).tolist()[:30]}')
notes = """# NOTES (door policy repair)
## Diagnosis (runs 1-14)
- Target env = same task, arm dynamics identical; GRIPPER IS WEAK: finger speed capped at 0.050 m/s in target (train up to 0.157); under sustained close/open command the finger velocity plateaus (force cap ~1/4 if damping 100, remembered value, unverified).
- Gripper responds to sign(a7) only (integrated command, 0.2/step) -> cannot ask for more force.
- Target 17/20 vs train 18/20 on the same initial states. Target failures: ep5, ep14 (finger 0 stalls on handle face, handle never enters gripper), ep1 (door reaches 0.303 then sags to 0.271).
- Geometry: finger axis = local y of eef_quat frame, depth = local x. Handle enters only when f0 >= ~0.035.
## Mechanism (runs 21-27)
- Policy gates its arm advance on finger opening, but reads it ~85% from finger 1 (obs 61), little from finger 0 (obs 60): fingers (0.022,-0.039) -> advance +28.5 mm/step, like fully open (+31.6); both closed -> retreat -22.
- Target: finger 0 lags finger 1 by up to 39 mm in entry (train q05 1.6 mm). Policy thinks open, pushes, friction holds weak finger.
- Pull: target hold has f0=0.040 (limit), f1=-0.0004 (closed on nothing); train f0=0.024,f1=-0.007. Swapping finger-1 reading alone restores pull cmd (+17.4 of a 15.3 gap).
- Lag events (>3 mm) mark 5/6 training failures too. Train failures 34/49/78 are different (fingers open, arm blocked 4.3 cm short) - not addressed.
## Edit saved (run 39), copy in /work/best_1
- Part 1 (W0 cols 60,61 + b0): share 0.29 of finger-1 reading moved to mirrored finger-0 input; exact on symmetric fingers. Target hold pull 87.7 -> 111.9 (train 98.6 -> 108.2).
- Part 2 (unit 61 of layer 0, W1 col 61, b1): detector of lag = -(f0+f1) > 3.5 mm (width 1.25 mm), minus 5*handle_q minus 30*hinge; injects the network's own hidden shift for 'both fingers read 2.5 cm less open'. Stuck push +31.6 -> -8.8 mm/step. Zero in pull/hold.
- Alternatives compared (run 36): A earlier opening via W2[7,29] (+6 steps lead; does not change stuck push 31.6 or pull 87.7; cannot help sweep contacts); B re-read only (pull 111.8, push 26.8); B+C chosen.
"""
open('/work/notes.md','w').write(notes); print('notes written', len(notes))
```
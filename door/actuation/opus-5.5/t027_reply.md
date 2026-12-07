HYPOTHESIS: The target environment applies actions 2 control steps late and uses a softer joint servo, kd 13.7±0.6 → 9.9±0.7, i.e. kp ≈50 → ≈25 at critical damping. The latency leaves the policy's fast velocity and wrist feedback lightly damped. The softer servo halves the torque per output, producing load-dependent posture drift and a stall at the latch.

With kp, kd and action scale all free, the action scale and kp are confounded, but the velocity-decay parameter is well identified: kd = 13.7±0.6 in training and 9.9±0.7 in target. Under robosuite's critical damping (kd = 2√kp) that means kp ≈47 → ≈25. So the servo really is softer; it is not a reduced action scale. Output-gain compensation by 2 is therefore physically justified, but only where the delayed loop tolerates it. I'll record the findings in /work/notes.md, then compare the candidate fix families in the closed-loop model across plausible plant variations: delay 1–3 steps, kp 20–35, plus the training plant. That checks robustness and how each edit would behave in the training environment. Candidates: (F1) velocity/acc read at half strength only, (F2) gain ×2 on joints 0–3 only, (F3) both, (F4) gain ×2 on all joints with half velocity, and position anticipation with τ=0.05 s.

```python
notes = """# Notes: Door policy repair
## Diagnosis (runs 1-26)
- Train success 94/100 (first 20: 18/20). Target 11/20. Target eps are slower (reach ~68 vs 47 steps; handle turned >0.6 at ~145 vs ~95).
- Failures (target eps 2,4,5,11-15): handle stalls at 1.03-1.16 rad, hinge ~0.04, gripper stays open; ep 9 fails in both envs.
- Rewards/is_success match obs[t+1] in both envs -> observations NOT delayed.
- Plant ID (free-space, inverted train plant): applied action in target ~ 0.65-0.73 * a_{t-2}; gripper also lags 2-3 steps.
- Servo fit: train kp~44-46, kd 13.7+-0.6, no delay; target best delay=2, kp~24-26, kd 9.9+-0.7 => kp 50->25 (critically damped), 2-step action latency.
- Action spectra: train arm/gripper actions chatter at period 2 (lag1 acf -0.5..-0.8); target shows period ~8 oscillation; band power (6-12 steps) 3-5x train.
- Linearized closed-loop model (policy Jacobian by finite differences + identified servo) reproduces: train fast mode period 2.5 |lam| 0.79; target period 9.3 |lam| 0.90.
  Gain x2 on all arm outputs -> unstable (|lam| 1.10, 96% of turn states). Fast mode lives in joints 4 (36-40%), 3 (18%), 6 (13%).
- Failing target eps drift in posture during turn (q1 0.61 vs 0.52 at hq 0.85, eef below handle), more saturated actions (j3 70% vs 36%) -> static torque deficit.
  At stall the policy pushes up/forward (a1~0, a2=a3=+1).
## Candidate edits (model numbers, turn median/p90 fast |lam|)
- c=1, vel/acc inputs x0.5: 0.787/0.926 (reach 0.719)
- c=2 j0-3, vel/acc x0.5: 0.862/1.009 (reach 0.786)
"""
open('/work/notes.md','w').write(notes)
cands2={'orig':([1]*7,1.0),'F1 vel.5':([1]*7,0.5),'F2 c2 j0-3':([2,2,2,2,1,1,1],1.0),'F3 c2 j0-3+vel.5':([2,2,2,2,1,1,1],0.5),
        'F3b c2 j0-2+vel.5':([2,2,2,1,1,1,1],0.5),'F4 c2 all+vel.5':([2]*7,0.5),'F5 c1.5 all+vel.5':([1.5]*7,0.5)}
plants=[('train kp50 d0',50,14.14,0),('tgt kp25 d2',25,10,2),('kp25 d1',25,10,1),('kp25 d3',25,10,3),('kp20 d2',20,8.94,2),('kp35 d2',35,11.83,2)]
rows=[]
for name,(cv,av) in cands2.items():
    r={'cand':name}
    for pn,kp,kd,d in plants:
        s=summarize2(closed_loop_eigs3(Kq,Kv,Ka,kp,kd,d,cv,av,av)); r[pn]=f"{s['fast_med']:.2f}/{s['fast_p90']:.2f}"
    rows.append(r)
print(pd.DataFrame(rows).to_string())
```
HYPOTHESIS: Two mechanisms. (1) The robot's near-goal 4–5 Hz oscillation comes from the policy's velocity read-outs having too much high-frequency loop gain for the robot's command path; edit A addresses this. (2) A smaller, environment-independent part of the hold offset arises because about 20% of the policy's error correction was delegated to body motion that never happens with the body held fixed. Raising the arm's error read-out makes the arm take over that share.

The static-equilibrium model validates well against training. The predicted hold distance (median 3.24 cm) matches the observed one (3.32 cm), with a per-rollout correlation of 0.83. Edit A leaves the equilibrium exactly unchanged, as designed. A + err5 ×1.25 moves it to median 2.81 cm, p90 4.10 cm, max 4.58 cm (from 4.66 and 5.09), which lifts the tail clear of the 5 cm limit. Before adopting a factor I want it pinned to the physical quantity rather than chosen by eye. The arm with the boosted error read-out should deliver, in one step, about the same fingertip correction that arm + body together delivered originally (0.76/0.75/0.85 cm per 1 cm goal shift in x/y/z). I will compute the arm-only response for err5 factors 1.25 and 1.35. I will also report the equilibria on the robot's goal 1–3 states and goal 0. If ×1.25 roughly matches the original arm + body response, it is the justified factor.

```python
for m in [1.0,1.25,1.35]:
    Wd={k:v.copy() for k,v in Wc.items()}; Wd['W0'][:,ERR_COLS]*=m
    s=f'err x{m}: arm one-step response per 1 cm goal shift (TRAIN hold) '
    for ax,dl in [('x',[0.01,0,0]),('y',[0,0.01,0]),('z',[0,0,0.01])]:
        ar,bo=goal_shift_response(Wd,S_tr[idx_tr],np.array(dl)); s+=f'{ax}: {ar.mean()*100:.2f} '
    print(s, ' | target (orig arm+body): x 0.76 y 0.75 z 0.85')
for name,Wd in [('A',Wc),('A+err1.25',WB)]:
    s=name+': robot-goal equilibria (cm) '
    for gid in [0,1,2,3]:
        es=[e for e in range(20) if tg['goal_id'][e]==gid]
        ds=[static_equilibrium(Wd,tg['obs'][e,int(tg['length'][e])-5])[0] for e in es]
        s+=f'g{gid}: {np.mean(ds)*100:.2f} '
    ds=[static_equilibrium(Wd,tr['obs'][e,380])[0] for e in [0,1,2,3]]
    s+=' | train rollouts 0-3: '+' '.join(f'{d*100:.2f}' for d in ds)
    print(s)
```
HYPOTHESIS: The robot's near-goal 4–5 Hz oscillation comes from the policy's velocity read-outs having too much high-frequency loop gain for the robot's command path; edit A addresses this. The residual ~3 cm hold offset (which makes goals 2 and 3 marginal) is the policy's own steady-state accuracy in both environments, and not an anticipation of the unapplied body commands.

The counterfactual refuted the body-anticipation idea. Making the action history report the true fixed body pose moves the commanded fingertip further from the goal: 3.19 → 3.90 cm in training (29% of rollouts improve) and 3.9–5.5 → 5.1–5.9 cm on the robot. The correlation between body commands and the vertical residual reflects a common cause (goal geometry), not a causal path. So the body outputs stay untouched. One more diagnostic on the offset: is it limited by the policy's position-error gain? I will scale the err5 read-out columns (all frames) by 1.3, 1.5 and 2 at training and robot hold states and look at the commanded-tip-to-goal distance. I will also check the loop low/mid-band margins for those scalings combined with A. If the offset barely moves, it is a learned bias and I will leave it. If it shrinks roughly in proportion while margins stay healthy, it is a candidate secondary edit, to be weighed carefully because it is not tied to the environment difference.

```python
ERR_COLS=GC['err5']
for m in [1.3,1.5,2.0]:
    Wd={k:v.copy() for k,v in Wc.items()}; Wd['W0'][:,ERR_COLS]*=m
    dt=cmd_dist_with_body(Wd,tr,succ)
    s=f'err x{m} (on top of A): TRAIN cmd tip-goal {dt.mean()*100:.2f} cm (A alone {cmd_dist_with_body(Wc,tr,succ).mean()*100:.2f}), frac improved {(dt<d_rec).mean():.2f}; '
    for gid in [1,2,3]:
        es=[e for e in range(20) if tg['goal_id'][e]==gid]
        s+=f'TG g{gid} {cmd_dist_with_body(Wd,tg,es,None,rows="last").mean()*100:.2f} '
    Jt=jac_W(Wd,S_tg[idx_tg]); Jr=jac_W(Wd,S_tr[idx_tr])
    Eo=loop_eigs(H_from_J(S_tg[idx_tg],Jt,fq,0.0218),G_tg,0.0218); Ec=loop_eigs(H_from_J(S_tr[idx_tr],Jr,fq,0.0218),G_tg,0.0218)
    s+=f"| robot loop cross [low|mid|high] osc [{cross_mag(Eo,0.3,2):.2f}|{cross_mag(Eo,2,4):.2f}|{cross_mag(Eo,4,10):.2f}] calm [{cross_mag(Ec,0.3,2):.2f}|{cross_mag(Ec,2,4):.2f}|{cross_mag(Ec,4,10):.2f}]"
    print(s)
```
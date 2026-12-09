HYPOTHESIS: The target controller's ±0.15 per-axis velocity limit (training passes up to 0.3), with 2-4 times more base latency, makes the robot execute a distorted base twist: unsaturated corrective components are relatively doubled, 55% of all steps and 67% near the goal. That causes contact errors, hand strikes and goal overshoots, and so many extra laps; Fix A is the cause-level correction.

The comparison table separates the candidates. On the target command path only Fix A executes the policy's intended twist exactly (0% of steps deviate by more than 10°, vs 55% for the original). The variant without compensation deviates in 52% of steps and flips the vy/wz sign in 7%, so the compensation is essential. The 0.35 rescale deviates in 4%. The input-side anticipation edit leaves the distortion untouched (55%), and its premise already failed in run 44. In the training environment (no 0.15 clip) Fix A would soften saturation (69% deviate), as expected: the edit is matched to the documented controller limit, which was the same in every logged session ([0.15, 0.15, 0.15]). Next I'll record all of this in /work/notes.md and keep Fix A saved as the current best. Then I'll look at the network's velocity output pathway (which layer-2 units drive vy/wz and how saturated they are), to make sure a rescale of rows 0-2 cannot interact badly with any unit that also feeds the arm rows. It cannot, because W3 rows are independent, but I want to document which units carry the base command for the final explanation.

```python
notes_add = """
## Fix A saved (run 41) -> /work/best_1 ; verified exact: edited outputs = 0.5*orig vel, arm identical (max diff 0.0)
- Walking controller tracks small cmds proportionally (no deadband) in target (run 43) -> halved small cmds executed.
- By phase (run 48): Fix A changes executed direction >10deg in 37% approach, 55% push, 67% near-goal steps; speed ~0.9x current; arm unchanged.
  Without last_action compensation: 3-9% vy/wz sign flips vs Fix A -> compensation needed.
- Goal-yaw crossings (run 47): 46% preceded by mostly-distorted cmds; executed |vx| share 0.43 vs intended 0.33.
- Failure r181051_06 (run 49): box at cm 0.09 then sweep-left executed (-0.14,+0.15,+0.15) vs intended (-0.14,+0.3,+0.3) -> knocked to 0.8 m.

## Rejected alternatives
- Input-side anticipation (Smith-predictor-like, W0 vel cols += tau*W0 ee cols): predicted ee_to_box no better than current (err 0.0247->0.0239 @0.1s),
  decisions at t+tau not better matched (sign agree 0.940->0.942) (run 44); does not fix distortion (55% dev) (run 50).
- Velocity-perception doubling (W0 cols 0,1,5 x2): 14-18% of target vx/vy go OOD; action effect ~0.02 (run 45).
- s=0.35: 4% deviation from intent, no principled reason; s<0.5 cannot lower saturated speed (controller clip still binds at large raw).
- Comparison (run 50) target: dev>10deg original 0.548, FixA 0.000, noComp 0.515, s0.35 0.037, anticipation 0.552.
- Observation shifts (gravity level, sh1 -0.12, box marker tilt, ee_z -6cm): policy insensitive (<=0.04 mean|da|).
"""
open('/work/notes.md','a').write(notes_add)
# network: which h2 units drive vy/wz
W3o=load_original('W3'); x,pre0,h0,pre1,h1,pre2,h2,out=policy_forward(W,tg_s)
contrib=np.abs(W3o[None,:,:]*h2[:,None,:]).mean(0)  # 8 x 128
for j,nm in enumerate(['vx','vy','wz']):
    top=np.argsort(-contrib[j])[:6]
    print(nm,'top h2 units',top,'share of |contrib|',np.round(contrib[j,top]/contrib[j].sum(),3),' these units arm share',np.round(contrib[3:,top].sum(0)/contrib[:, top].sum(0),2))
print('fraction of h2 contribution to vel rows from units that also contribute >50% to arm rows:', np.round(sum(contrib[0:3,u].sum() for u in range(128) if contrib[3:,u].sum()>contrib[0:3,u].sum())/contrib[0:3].sum(),3))
```
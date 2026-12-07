HYPOTHESIS: The target pot is scaled 1.2x, so its handle bars sit 2.8 cm higher and 1.4 cm farther out. The policy's saturated feedforward approach has no height feedback relative to the handle, so the outer finger lands on top of the bar (or the inner finger on the rim) about 5 cm inward. The policy then pushes down harder than outward and stays stuck. A secondary effect: it holds the pot about 2.8 cm lower than in training.

The hover check turned up an unexpected situation. In training, robot0 is often (961 states, 28 episodes) at rest, aligned with the handle, 1-3.5 cm above `handle_xpos`, fingers counted as open (> 0.03). There the policy's own vertical command is weak (-3.9 mm/step), and adding the drive turns it upward (+13 to +17). In the 3 target episodes with such robot0 states the original command is strongly downward (-32), and stays downward with the drive (-14 at amplitude 1.5). Robot1 is borderline: about zero at amplitude 1.5, -3 at 1.2.

These states may belong to the lift or hold phases, for example robot0 supporting the pot from above the bar with its fingers partly open. If so, the drive could disturb the hold in the target even though the gate is off in "held" states. I'll characterise them: timing, phase flags, finger opening, whether the pot is lifted. I'll also check how often the E gate fires in target states where the pot is lifted. If the drive fires during lift or hold, I'll add a lift-phase exclusion (pot height is in the observation) or lower the amplitude.

```python
m_ = rest_aligned_mask(tr, d0r, d1r, 0)
ee_, tt_ = np.where(m_)
ph_ = tr['phases'][m_]
print('TR r0 rest-aligned: t percentiles', np.percentile(tt_, [10,50,90]), '| phase fractions', dict(zip(['reach0','reach1','grasp0','grasp1','lift','succ'], np.round(ph_.mean(0),2))))
print('  gripper qpos r0 pct', np.round(np.percentile(tr['obs'][m_][:,65],[10,50,90]),4), ' grip cmd preclip mean', preclip_all(orig, tr['obs'][m_][::5])[:,7].mean().round(2))
print('  height above handle pct', np.round(np.percentile(-tr['obs'][m_][:,15],[10,50,90])*100,2), 'inward pct', np.round(np.percentile(-d0r[m_][:,1],[10,50,90])*100,2))
# gate during lifted target states (pot bottom >2cm), any grasp state
for env, D in [('TG',tg)]:
    lifted = D['phases'][...,4]
    for r in (0,1):
        g_ = gate_vals(WE, D['obs'][lifted][::2])[r]
        gr_ = gate_vals(WE, D['obs'][D['phases'][...,2+r]][::2])[r]
        print(f'TG r{r}: gate in lifted states mean {g_.mean():.3f} frac>0.5 {np.mean(g_>0.5):.3f} | in grasp_r states mean {gr_.mean():.3f}')
# gripper qpos of open vs closed for reference
print('qpos r0 pct all train', np.round(np.percentile(tr['obs'][...,65],[5,25,50,75,95]),4))
```
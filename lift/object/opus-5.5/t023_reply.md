HYPOTHESIS: The target cube is larger and much heavier. Its unanticipated weight makes the policy's proportional height feedback sag ~0.9 cm during the carry, leaving the cube near or below the 0.84 m threshold. The fix is to add the missing anticipatory torque through the network's own grasp/carry units.

The unit scan found one exceptionally clean unit: h1 unit 125. Its oriented gate is ≤ 0.02 (p95) throughout the approach in both environments, 0.97-1.0 during the carry (p10 0.92-0.99), 0.62-0.75 when closed on the cube on the table, and ~1 when closed on nothing. It looks like the network's "gripper closed / grasp mode" signal. For weight anticipation this is a physically sensible trigger: once the gripper has closed, the policy should expect to carry the cube's weight, and a partial value at lift-off helps the lift. Next I will confirm what unit 125 reads (finger readings vs. arm state) with counterfactuals and trace it over time through grasp, lift and missed-grasp episodes. Specifically, I want to see whether it switches off again when the gripper reopens for a regrasp. If it tracks finger closure, turns on within a few steps of the close and off on reopening, it is a suitable gate.

```python
for (D,e,lab) in [(tg,4,'tg4'),(tg,2,'tg2'),(tg,18,'tg18'),(tr,84,'tr84'),(tg,10,'tg10')]:
    o=D['obs'][e]; H=h1_of(o)
    st=[60,76,78,80,82,84,86,88,90,95,100,110,120,130,150,200,250,300,400,499]
    print(lab, 'u125:', ' '.join(f'{t}:{H[t,125]:+.2f}/{o[t,56]-o[t,57]:.3f}/{D["actions"][e][t,7]:+.1f}' for t in st))
# counterfactuals on unit 125
for nm,X0 in [('carry',Ct),('approach',At),('empty',Et)]:
    out=[nm, 'base %.3f'%h1_of(X0)[:,125].mean()]
    for k in ['cube_on_table','fingers_open','fingers_closed0','no_vel','cube_far']:
        out.append('%s %.3f'%(k,h1_of(cf_carry(X0,k))[:,125].mean()))
    print(' | '.join(out))
# finger-separation sweep on approach states (fingers set to symmetric sep)
for sp in [0.08,0.075,0.07,0.065,0.06,0.05,0.04,0.02]:
    X=At.copy(); X[:,56]=sp/2; X[:,57]=-sp/2
    Y=Ct.copy(); Y[:,56]=sp/2; Y[:,57]=-sp/2
    print('sep %.3f  u125 approach %.3f  carry %.3f'%(sp,h1_of(X)[:,125].mean(),h1_of(Y)[:,125].mean()))
```
HYPOTHESIS: The target pot's body is larger (rim/handles +2.8 cm higher, handles 1.4 cm further out; mass ~unchanged). The policy's approach descent is an open-loop program, spread over many hidden units and largely saturated, that ignores object height and stops only on contact. In the taller-pot environment the fingertips reach rim height too early relative to the outward progress and jam on the rim. The lift also stops at about the training absolute handle height, leaving the bottom marginal.

The attribution shows no compact "descent" unit set. The approach vertical command is −62 mm (pre-clip) built from −89 mm of descending and +29 mm of ascending contributions over many units, so the commanded joint actions are probably clipped at ±1 during the approach. If so, the approach speed is set by the clip, and rescaling weights would change nothing until the pre-activations drop below 1. That matters for which kind of edit can work at all. Next I'll measure, per joint and per robot, how often the pre-clip action exceeds ±1 in the approach window (steps 0–25) and in the grasp and hold windows, in training and target data. I'll also check which joints carry the descent, using the z-row of the Jacobian times the action.

```python
def preclip(O): return policy_forward(Wo, O)[-1]
for nm, O_ in [('train', Ro), ('target', To)]:
    for (s0,s1,lab) in [(0,26,'approach'),(26,60,'grasp'),(150,500,'hold')]:
        X = O_[:, s0:s1].reshape(-1,119); pc = preclip(X)
        sat = (np.abs(pc)>1).mean(0)
        print(nm, lab, 'sat frac robot0 j0-6', sat[0:7].round(2), 'g', sat[7].round(2), '| robot1', sat[8:15].round(2), 'g', sat[15].round(2))
# z-contribution per joint in approach (train)
X = Ro[:, 5:26].reshape(-1,119); a_ = policy_act(Wo, X)
for r in [0,1]:
    J = jac6(X[:, 19+50*r:26+50*r], fkp[r])
    contrib = 0.05*J[:, 2, :]*a_[:, 8*r:8*r+7]*1000
    print('robot', r, 'approach z-cmd per joint mm', contrib.mean(0).round(2), ' Jz', J[:,2,:].mean(0).round(2), ' mean action', a_[:, 8*r:8*r+7].mean(0).round(2))
```
HYPOTHESIS: the policy has native "holding" detector units (layer 1: unit 125 is +0.994 in the training hold and -0.999 in the approach; unit 64 is the mirror image). In the target hold these units are noticeably weaker (125: 0.891, 64: -0.847), which suggests the shifted width and cube-height readings take the network partly out of its hold mode. The extra payload then pushes the sag on top of that.

If so, correcting the readings should bring these units back toward their training values. I'll test that with counterfactual forward passes on the target hold states, correcting cube z and gripper-to-cube z (by -3.6 mm) and/or width (the pivot-at-open map with k = 1.2), and report units 125 and 64 and the other top gate units. I'll also trace unit 125 through all phases in both environments.

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
units1 = [125, 64, 191, 104, 13, 168]
def h1_of(O, units=units1):
    return policy_forward(W, O)[4][:, units].mean(0)
print('units', units1)
for ph in ['approach','descent','closing','liftup','hold']:
    print(ph, ' TR', h1_of(PS_tr[ph]), ' TG', h1_of(PS_tg[ph]))
Oh = PS_tg['hold']
print('--- target hold, counterfactual input corrections')
print('orig                  ', h1_of(Oh))
print('z (cz,g2c -3.6mm)     ', h1_of(mod_z(Oh,-0.0036)))
print('width k=1.2           ', h1_of(mod_open(Oh,1.2)))
print('width k=1.25          ', h1_of(mod_open(Oh,1.25)))
print('both                  ', h1_of(mod_open(mod_z(Oh,-0.0036),1.2)))
print('--- train hold, with target-like input shift')
Oht = PS_tr['hold']
print('orig                  ', h1_of(Oht))
print('width wider (1/1.2)   ', h1_of(mod_open(Oht,1/1.2)))
print('z +3.6                ', h1_of(mod_z(Oht,0.0036)))
# which inputs drive unit 125 in layer 0->1? top |W1[125,:]| layer0 units and their top input
w1 = W['W1'][125]; top0 = np.argsort(-np.abs(w1))[:8]
print('unit125 top layer0 inputs:', top0, w1[top0])
# and in time: unit 125 across the full episode for one target episode (ep 4) and train ep 4
for nm,o in [('tr',o_tr),('tg',o_tg)]:
    h = policy_forward(W, o[4])[4][:,125]
    print(nm,'ep4 unit125 at t=0,40,80,85,88,90,95,100,120,200,400:', h[[0,40,80,85,88,90,95,100,120,200,400]])
```
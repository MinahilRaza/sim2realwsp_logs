HYPOTHESIS: the spring-loaded lever both (a) closes the fingers during the turn, which removes the policy's learned "push" cue for the elbow/wrist (a[3], a[5]), and (b) shifts the hand forward/down relative to the lever, which changes what the shoulder/base joints (a[0]-a[2]) do; together the hand stops pressing the lever and slides off, letting the handle spring back.

Restoring open fingers on target turn states recovers a[3] (0.38→0.68-0.85) and a[5] (0.21→0.4-0.52), but a[0], a[1], a[2] stay well below training (0.34/0.43/0.16 vs 0.73/0.91/0.41), so a second pathway is involved. To interpret the joint actions physically I will estimate the eef Jacobian in the turn configuration from training data (linear map from joint velocities to eef displacement, a data model only), then express the mean training and target actions as intended eef motion directions. This will show whether the training policy presses the hand toward the door/down while the target policy does not, and which joints carry that component.

```python
from numpy.linalg import lstsq
m=turn_mask(o_tr); 
# consecutive pairs within turn phase
idx=np.argwhere(m[:,:-1]&m[:,1:])
qd=o_tr[idx[:,0],idx[:,1],35:42]; de=o_tr[idx[:,0],idx[:,1]+1,49:52]-o_tr[idx[:,0],idx[:,1],49:52]
J,_,_,_=lstsq(qd, de, rcond=None)  # de ≈ qd @ J  (J: 7x3, per-step)
pred=qd@J; print("Jacobian fit R2 per axis:", 1-((de-pred)**2).sum(0)/((de-de.mean(0))**2).sum(0))
Jd=J/0.05  # eef displacement per unit q-displacement (dt cancels since qd*dt = dq): actually qd is rad/s, dt=0.05
print("eef displacement (m) per rad of each joint (x,y,z):\n", Jd.round(3))
# intended eef motion for mean actions (0.05 rad * a): 
for name,a in [('train turn',at.mean(0)[:7]),('target turn',ag.mean(0)[:7]),('target fingers-open cf',np.array([0.38,0.37,0.21,0.85,-0.18,0.52,0.21]))]:
    print(name, "-> eef dir (m per step of target motion):", (0.05*a@Jd).round(4))
# also per-joint contributions for training mean action
print("per-joint eef contribution (train mean action):\n", (0.05*at.mean(0)[:7][:,None]*Jd).round(4))
```
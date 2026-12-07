HYPOTHESIS: The target gripper has a much lower finger force limit (finger speed capped at 0.050 m/s); the policy opens the fingers only as the fingertips arrive at the handle and then pushes the arm forward regardless, and when finger 0 lands on the handle face before it is about 0.035 m open the weak actuator cannot slide it outward under that push, so the handle never enters the gripper; a looser hold during the pull is a secondary effect.

The unit traces show that the "near the handle" units (29, 87, 75, 10) switch at about t=21-27, a few steps before a[7] crosses zero, so the network does carry an earlier signal that the gripper output could use. However, the geometry is tight: finger 0 leads the sideways sweep, the handle is about 4 cm tall across the finger axis, and depth clearance during the sweep is only 4-10 mm, so opening much earlier risks finger 0 striking the handle edge. I also noticed that the same stuck-finger pattern exists in training twins 9 and 11 (finger 0 full opening delayed past t=115), so the weak gripper aggravates an existing weakness. A second possible lever is the arm: if the policy's forward advance depended on how open the fingers are, the slower fingers would delay it naturally. I will test that now with counterfactuals on recorded pre-advance states (t=38-48): set the finger observations to fully open or nearly closed and measure the change in the arm action along the advance direction, which I will estimate from the data as the joint-space direction that reduces the handle's depth coordinate.

```python
# data model: one-step change of handle local coords from joint deltas, pre-contact approach states (train)
rows_X=[]; rows_Y=[]
for e in range(100):
    for t in range(28,46):
        if abs(To[e,t,13])<0.004 and abs(To[e,t+1,13])<0.004:
            rows_X.append(To[e,t+1,14:21]-To[e,t,14:21]); rows_Y.append(HLt[e,t+1]-HLt[e,t])
X = np.array(rows_X); Y = np.array(rows_Y)
J, res, rk, sv = np.linalg.lstsq(X, Y, rcond=None)     # Y ≈ X @ J ; J: (7,3)
pred = X@J
print('n', len(X), ' R2 per local axis', (1-((Y-pred)**2).sum(0)/((Y-Y.mean(0))**2).sum(0)).round(3))
print('J (d local[x,y,z] per rad of each joint):\n', J.round(3))
adv_dir = -J[:,0]            # joint-delta direction that reduces depth x (advance), unnormalised
print('advance sensitivity per joint (m of depth reduction per rad):', adv_dir.round(3))

def adv_rate(actions):       # predicted depth reduction per step (m) for clipped actions, target = q + 0.05 a (upper bound: full tracking)
    return 0.05*np.clip(actions[...,:7],-1,1)@adv_dir
# counterfactual on pre-advance states
m_states = []
for e in range(100):
    for t in range(38,49):
        m_states.append(To[e,t])
S = np.array(m_states)
base = a_out(W,S)
def with_fingers(S, f0, f1, v0=0.0, v1=0.0):
    S2 = S.copy(); S2[:,60]=f0; S2[:,61]=f1; S2[:,62]=v0; S2[:,63]=v1; return S2
for (f0,f1) in [(0.04,-0.04),(0.03,-0.03),(0.02,-0.02),(0.01,-0.01),(0.002,-0.002),(0.022,-0.039),(0.04,-0.022)]:
    o = a_out(W, with_fingers(S,f0,f1))
    print(f'fingers ({f0:.3f},{f1:+.3f}) vel 0: advance rate {1000*adv_rate(o).mean():+.2f} mm/step (recorded-state baseline {1000*adv_rate(base).mean():+.2f}); mean clipped arm action', np.clip(o[:,:7],-1,1).mean(0).round(2), ' a7', o[:,7].mean().round(2))
```
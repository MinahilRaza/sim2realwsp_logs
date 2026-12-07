HYPOTHESIS: the target environment perturbs the carton-position observation (a ~+1.5 cm x/y bias plus several-mm noise on milk_pos, and a non-zero, differently computed milk_to_eef_pos), so the policy misjudges where the carton is and grasps late or misses.

Step-0 data show the arm is identical but the carton position reads +1.3–2.1 cm in x and y with ~3 mm noise in z, and milk_to_eef_pos is non-zero at step 0 in the target (it is exactly 0 in training, as robosuite's cache gives). Over the first 40 steps, before the arm touches it, the target's carton z fluctuates by ±4 mm whereas in training it settles to a constant — so the position signal is noisy, not the physical carton. I'll now test whether this is observation noise or physical: compare milk_quat over time at rest, check whether milk_to_eef_pos equals R^T(milk_pos − eef_pos) at the same or the previous step, and estimate the bias/noise statistics across all target episodes during the pre-contact period.

```python
from scipy.spatial.transform import Rotation as R
# quat over first 40 steps target seed0
print('milk_quat tg seed0 first steps:\n', o_tg[0,:40:5,10:14])
print('milk_quat tr seed0 first steps:\n', o_tr[0,:40:5,10:14])
# relative pos consistency check
def rel(o, t):
    Rm = R.from_quat(o[t,52:56]).as_matrix()
    return Rm.T @ (o[t,7:10]-o[t,49:52])
for i in [0,1]:
    o=o_tg[i]
    for t in [1,2,3,10,20]:
        print('tg seed',idx[i],'t',t,'obs rel',o[t,0:3],'same-step',rel(o,t),'prev-step',rel(o,t-1))
o=o_tr[0]
for t in [1,2,10]:
    print('tr t',t,'obs rel',o[t,0:3],'same-step',rel(o,t),'prev-step',rel(o,t-1))
```
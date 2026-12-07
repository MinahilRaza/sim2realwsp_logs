
HYPOTHESIS: The target environment corrupts or shifts the observed carton position (milk_pos). This is the only field that differs at step 0 between matched episodes, by up to 2.55 cm, so the policy reaches for the wrong place.

Every observation field is identical at step 0 for matched seeds except milk_pos, which differs by up to 0.0255 m. This means either the carton starts somewhere else, or only the milk_pos reading is offset or noisy. To tell these apart I will check whether the step-0 difference is a constant offset or random per episode. I will also test whether milk_pos agrees with milk_to_eef_pos, which is computed from the true positions. The check is R^T(milk_pos[t-1] − eef_pos[t-1]) against milk_to_eef_pos[t]. If this is consistent in training but not in target, the milk_pos observation itself is corrupted (an offset, noise or a delay). If it is consistent in both, the carton is physically displaced. I will also log the findings so far to notes.md.

```python
from scipy.spatial.transform import Rotation as Rr
def consist(O):
    # predicted milk_to_eef at t from fields at t-1
    E,T,_=O.shape
    mp=O[:,:-1,7:10]; ep=O[:,:-1,49:52]; q=O[:,:-1,52:56]
    R=Rr.from_quat(q.reshape(-1,4)).as_matrix().reshape(E,T-1,3,3)
    pred=np.einsum('etji,etj->eti',R,mp-ep)
    act=O[:,1:,0:3]
    return pred-act
dtr=consist(Oo); dtg=consist(To)
print('train consistency err (abs mean, max):', np.abs(dtr).mean(), np.abs(dtr).max())
print('target consistency err (abs mean, max):', np.abs(dtg).mean(), np.abs(dtg).max())
print('target per-episode mean err vector (gripper frame):')
print(np.c_[seeds_tg, dtg.mean(1), np.abs(dtg).max(1)])
print('step0 milk_pos diff target-train:')
print(np.c_[seeds_tg, To[:,0,7:10]-Om[:,0,7:10]])
# does the diff vary over time while carton at rest? look at first 40 steps of milk_pos target vs train
for i in [0,1,4]:
    print(seeds_tg[i], 'tg milk_pos t0..5', To[i,:6,7:10].round(4).tolist())
    print('   tr', Om[i,:6,7:10].round(4).tolist())
```
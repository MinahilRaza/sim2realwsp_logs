HYPOTHESIS: the target has white noise of about 3 mm (std) on the cube_pos and gripper_to_cube_pos observations, plus a probable +1 cm bias in x, and the noisy and biased cube position drives the policy's reach and grasp errors.

The cube position jitters by about 3 mm per step in the target (step-diff std about 4.2 mm, so σ ≈ 3 mm on each axis) while the cube is static on the table, and not in training. The eef is not noisy. Noise therefore affects the cube_pos and g2c inputs. The +1 cm x offset at step 0 is significant (mean +0.0099, SE about 0.0007). I can't yet tell whether it's an observation bias or a real cube displacement. The reward is computed from the true simulator state, so I can invert it, when the grasp term is 0, to get the true gripper-to-cube distance. Then I compare it with the observed ‖g2c‖ in both datasets and fit a possible constant offset.

```python
def d_from_reward(r):
    reach = 2.25*r
    return np.arctanh(np.clip(1-reach, -0.999999, 0.999999))/10.0
# training check: use steps with r<0.40 (grasp=0 certainly)
for nm,O,R in [('train',O_tr,R_tr),('target',O_tg,R_tg)]:
    m = (R<0.40) & (R>0.02)
    m[:,60:] = False   # early reach phase only first 60 steps
    d_r = d_from_reward(R[m]); d_o = np.linalg.norm(O[:,:,7:10][m],axis=-1)
    print(nm, 'n', m.sum(), 'mean(d_obs - d_rew)', (d_o-d_r).mean().round(5), ' std', (d_o-d_r).std().round(5))
# fit constant offset b so that ||g2c_obs - b|| = d_rew in the target (model of the data, 3 params)
from scipy.optimize import least_squares
m = (R_tg<0.40)&(R_tg>0.02); m[:,60:] = False
G = O_tg[:,:,7:10][m]; dr = d_from_reward(R_tg[m])
res = least_squares(lambda b: np.linalg.norm(G-b,axis=1)-dr, x0=np.zeros(3))
print('fitted offset b (obs g2c - true g2c) target:', res.x.round(4), 'resid std', res.fun.std().round(5), 'n', m.sum())
mt = (R_tr<0.40)&(R_tr>0.02); mt[:,60:] = False
Gt = O_tr[:,:,7:10][mt]; drt = d_from_reward(R_tr[mt])
res2 = least_squares(lambda b: np.linalg.norm(Gt-b,axis=1)-drt, x0=np.zeros(3))
print('fitted offset b train:', res2.x.round(4), 'resid std', res2.fun.std().round(5))
```
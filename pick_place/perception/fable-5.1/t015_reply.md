HYPOTHESIS: the target adds a constant (+1.5, +1.5, 0) cm world-frame bias plus σ≈3 mm white noise to the carton-position observation; the policy reads the carton mainly through the gripper-frame milk_to_eef_pos, so the hand descends ~2 cm off the true carton, knocks or pushes it, and the grasp fails or comes too late.

Fix A (quaternion-linear) cuts the action discrepancy from the ideal de-biased behaviour by 92% overall (0.070→0.005) and by >98% in carry/place, versus 67% for the constant-correction Fix B, with gripper-sign disagreement at 0.18% vs 0.70% of steps, so A is the better variant. Before saving I want to rule out any additional, non-sensing difference in the target (dynamics, gripper, carton mass): I'll compare the one-step joint response to actions (a simple descriptive linear model Δq_{t+1} ≈ α·a_t + β·q̇_t per joint, fitted separately on each environment's data as a model of the data, not of the policy) and the gripper-finger response to the gripper command, between training and target. If coefficients and residuals agree, the sensing bias is the only change and I save Fix A.

```python
def dyn_fit(Ob, Ac):
    q = Ob[:,:,14:21]; qd = Ob[:,:,35:42]
    dq = q[:,1:]-q[:,:-1]; a = Ac[:,:-1,:7]; v = qd[:,:-1]
    out=[]
    for j in range(7):
        X = np.c_[a[...,j].ravel(), v[...,j].ravel(), np.ones(a[...,j].size)]
        y = dq[...,j].ravel()
        coef,res,_,_ = np.linalg.lstsq(X,y,rcond=None)
        out.append(np.r_[coef, np.std(y-X@coef)])
    return np.array(out)
print('train dyn fit per joint [alpha(a), beta(qd), const, resid_std]:\n', dyn_fit(O, Ar))
print('target dyn fit:\n', dyn_fit(Otg, Atg))
# gripper: finger qpos response to a7
def grip_fit(Ob, Ac):
    g = Ob[:,:,60]; dg = g[:,1:]-g[:,:-1]; a7 = Ac[:,:-1,7]; gv = Ob[:,:-1,62]
    X = np.c_[a7.ravel(), g[:,:-1].ravel(), np.ones(a7.size)]; y=dg.ravel()
    coef,_,_,_ = np.linalg.lstsq(X,y,rcond=None); return coef, np.std(y-X@coef)
print('gripper fit train', grip_fit(O,Ar)); print('gripper fit target', grip_fit(Otg,Atg))
# gripper_qpos range in both
print('gripper qpos range train', O[...,60].min(), O[...,60].max(), ' target', Otg[...,60].min(), Otg[...,60].max())
# lift dynamics: carton z vs eef z while grasped (offset constant?) 
for nm,Ob,ph in [('train',O,ph_tr),('target',Otg,ph_tg)]:
    mk = ph[:,:,2]  # lift
    print(nm, 'carton z - eef z while lifted: mean', (Ob[mk][:,9]-Ob[mk][:,51]).mean(), 'std', (Ob[mk][:,9]-Ob[mk][:,51]).std())
```
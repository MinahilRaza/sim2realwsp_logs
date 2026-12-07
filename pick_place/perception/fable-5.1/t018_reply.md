HYPOTHESIS: the target adds a constant (+1.5, +1.5, 0) cm world-frame bias plus σ≈3 mm white noise to the carton-position observation; the policy reads the carton mainly through the gripper-frame milk_to_eef_pos, so the hand descends ~2 cm off the true carton, knocks or pushes it, and the grasp fails or comes too late.

The quaternion-linear correction is accurate early (≈1 mm) but its residual grows when the gripper rotates near grasp time (mean 3.3 mm, max 17 mm in the 10 steps before grasp), so I want to see how the gripper orientation varies across episodes at grasp (does it track the carton yaw?) and how the residual is distributed across the 100 initial states. If a minority of episodes have >8 mm residuals, I'll consider improving the approximation (e.g. a second linear input, such as a term in the carton-relative quaternion, or a better-centred expansion), and I'll quantify what residual the policy can tolerate by looking at the spread of the true gripper-frame carton offset at grasp onset in training (std 1.1/0.6/1.1 cm), which the policy evidently handles.

```python
pre10_ep = np.full(100, np.nan); dev_ep = np.full(100,np.nan); comp_ep = np.full((100,3),np.nan)
for s in range(100):
    g=tr['phase_first_step'][s,1]
    if g>10:
        pre10_ep[s]=err_tr[s,g-10:g].mean(); dev_ep[s]=np.linalg.norm(O[s,g-10:g,52:56].mean(0)-q0)
        comp_ep[s]=(G_tr[s,g-10:g]-ap_tr[s,g-10:g]).mean(0)
ok=~np.isnan(pre10_ep)
print('pre-grasp residual quantiles (mm):', np.round(np.quantile(pre10_ep[ok],[0.5,0.75,0.9,0.95,1.0])*1000,1))
print('episodes with residual>8mm:', np.where(pre10_ep>0.008)[0], ' their residual comps (mm):\n', np.round(comp_ep[pre10_ep>0.008]*1000,1))
print('corr(residual, |q-q0|)', np.corrcoef(pre10_ep[ok], dev_ep[ok])[0,1])
# gripper yaw at grasp vs carton yaw
def yaw_of(q): return R.from_quat(q).as_euler('xyz')[...,2]
gy=[]; cy=[]; 
for s in range(100):
    g=tr['phase_first_step'][s,1]
    if g>0: gy.append(yaw_of(O[s,g,52:56])); cy.append(yaw_of(O[s,g,10:14]))
gy=np.array(gy); cy=np.array(cy)
print('gripper yaw at grasp: mean', gy.mean(), 'std', gy.std(), ' range', gy.min(), gy.max())
print('corr gripper yaw vs sin(2*carton yaw), cos(2*carton yaw):', np.corrcoef(gy, np.sin(2*cy))[0,1], np.corrcoef(gy, np.cos(2*cy))[0,1])
# eef euler at grasp (roll, pitch) spread
eul = R.from_quat(np.array([O[s,tr['phase_first_step'][s,1],52:56] for s in range(100) if tr['phase_first_step'][s,1]>0])).as_euler('xyz')
print('eef euler at grasp mean', eul.mean(0), 'std', eul.std(0))
```
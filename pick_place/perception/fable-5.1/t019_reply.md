HYPOTHESIS: the target adds a constant (+1.5, +1.5, 0) cm world-frame bias plus σ≈3 mm white noise to the carton-position observation; the policy reads the carton mainly through the gripper-frame milk_to_eef_pos, so the hand descends ~2 cm off the true carton, knocks or pushes it, and the grasp fails or comes too late.

The residual of the first-order correction at grasp time is small for most initial states (median 2.6 mm, 90th percentile 6.7 mm) and large (7–12 mm along the gripper y axis) only in 4 of 96 episodes where the gripper yaw deviates ~1 rad from typical (correlation 0.97 with |q−q0|); the policy itself grasps with a natural spread of (1.1, 0.6, 1.1) cm, so most of the residual is within its tolerance. As a diagnostic of how much better any *linear* function of the quaternion could do, I compute the least-squares linear fit of the geometric function R(q)^T b over the training orientation distribution (a model of the data only, not used for weights unless it is clearly better and I decide to adopt it with justification) and compare its residual tail with the Taylor expansion; I also check whether expanding around a slightly different q0 reduces the tail.

```python
Xq = O[mask_task][:,52:56]; Yg = G_tr[mask_task]
Xa = np.c_[Xq, np.ones(len(Xq))]
coef,_,_,_ = np.linalg.lstsq(Xa, Yg, rcond=None)   # diagnostic floor for linear-in-q estimators
fit = Xa@coef
print('LS linear-in-q floor on task steps: mean abs', np.abs(Yg-fit).mean(0), 'rms', np.sqrt(((Yg-fit)**2).mean()))
print('Taylor (current):            mean abs', np.abs(Yg-(f0+(Xq-q0)@J.T)).mean(0), 'rms', np.sqrt(((Yg-(f0+(Xq-q0)@J.T))**2).mean()))
# pre-grasp-10 residual tail with LS fit vs Taylor
def pre10_res(func):
    out=[]
    for s in range(100):
        g=tr['phase_first_step'][s,1]
        if g>10: out.append(np.linalg.norm(G_tr[s,g-10:g]-func(O[s,g-10:g,52:56]),axis=-1).mean())
    return np.array(out)
r_T = pre10_res(lambda q: f0+(q-q0)@J.T); r_L = pre10_res(lambda q: np.c_[q,np.ones(len(q))]@coef)
print('pre-grasp residual quantiles (mm) Taylor:', np.round(np.quantile(r_T,[0.5,0.9,0.95,1])*1000,1), ' LS floor:', np.round(np.quantile(r_L,[0.5,0.9,0.95,1])*1000,1))
# how do the 4 outlier episodes grasp (gripper euler) vs typical?
for s in [24,40,79,97]:
    g=tr['phase_first_step'][s,1]
    print(s, lab_tr.label[s], 'eef euler at grasp', R.from_quat(O[s,g,52:56]).as_euler('xyz'), 'carton yaw', yaw_of(O[s,g,10:14]))
```
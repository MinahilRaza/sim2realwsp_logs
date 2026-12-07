HYPOTHESIS: Unchanged. The target adds a world-frame bias b = (+1.49, +1.50, 0) cm plus about 3 mm white noise to the carton position, and that perturbation also enters milk_to_eef_pos, rotated by the current gripper orientation. The policy aims about 2.1 cm off the real carton.

The exact robosuite formula is now identified, with zero error on the training data: milk_to_eef_pos[t] = R_t^T (milk_pos[t−1] − eef_pos[t]). The carton position is lagged, while the gripper position and orientation are current. I'll test two models of how the target perturbation enters this field during the rest period, where the true carton position is known from the matched training episode:
- (A) the current step's perturbation, added on top: R_t^T p_t;
- (B) computed from the previous step's corrupted milk_pos: R_t^T (milk_obs[t−1] − eef[t]).

Whichever model reproduces the target observations to within about 0.1 mm tells me how to simulate the target sensor on all 100 training rollouts.

```python
errA=[]; errB=[]
for e in range(20):
    for t in range(1,30):
        Rc = Rot.from_quat(o_tg[e,t,F['eef_quat']])
        true_tm1 = o_tr[e,t-1,F['milk_pos']]; true_t = o_tr[e,t,F['milk_pos']]
        clean = Rc.inv().apply(true_tm1 - o_tg[e,t,F['eef_pos']])
        pA = clean + Rc.inv().apply(o_tg[e,t,F['milk_pos']] - true_t)
        pB = Rc.inv().apply(o_tg[e,t-1,F['milk_pos']] - o_tg[e,t,F['eef_pos']])
        errA.append(np.abs(pA-o_tg[e,t,0:3]).max()); errB.append(np.abs(pB-o_tg[e,t,0:3]).max())
print('model A (current perturbation added) median', np.median(errA), 'max', np.max(errA))
print('model B (from lagged corrupted milk_pos) median', np.median(errB), 'max', np.max(errB))
# is the carton z during rest identical between train/target? (settling)
print('train milk z steps 0-5', o_tr[0,:6,9])
```
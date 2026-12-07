HYPOTHESIS: The target carton is about 3.8 cm shorter, so the policy's height-blind anticipatory close lands in the gable zone. A gate on the gripper referenced to the carton top, active only while the carton is in the start bin, addresses that cause.

G2 (s0 = −2 cm, K = 8) removed every target pre-grasp close above −1.5 cm and left the post-place gripper untouched (0–0.1% flips).
- **Unexplained training closes:** 346 training pre-grasp close commands at s > −1.5 cm survived the gate. I need to find out which states these are.
- **Collateral bias in the target:** folding units 88 and 222 shifts the target's intended hand offset by about 0.4–0.6 mm (signed mean), with an rms of 2–3.6 mm. That is small next to the typical 20–50 mm intended offsets, but worth reducing if better units exist.
- **Crash:** my descent check crashed on a shape bug.

In this block I will:
1. Fix the bug and rerun the check that the arm keeps descending when the fingers are held open.
2. Inspect the 346 surviving training closes (carton y and height, s, episode).
3. Rank all layer-0 and layer-1 units by a first-order importance statistic for arm output, computed over the pre-grasp and held phases in both environments. That tells me whether units 88 and 222 are a poor choice of units to repurpose.

```python
def dp_q(q, a_): return fk_pos(q+0.05*a_[:,:7]) - fk_pos(q)
over = (base_a[:,7]>0)&(aG[:,7]<=0)&np.concatenate([Mtr[0],Mtg[0]])
Xo = allX[over].copy(); Xo[:,O['gripper_qpos']] = np.array([0.04,-0.04]); Xo[:,O['gripper_qvel']] = 0.0
dz_rec = dp_q(allX[over][:,O['joint_pos']], base_a[over])[:,2]*1e3
aO2 = np.clip(policy_forward(WG, Xo)[-1],-1,1); dz_open = dp_q(Xo[:,O['joint_pos']], aO2)[:,2]*1e3
print('overridden states', over.sum(), 'intended dz mm: recorded', np.percentile(dz_rec,[10,50,90]).round(1), ' fingers-open', np.percentile(dz_open,[10,50,90]).round(1), ' frac descending', (dz_open<0).mean().round(3))
# surviving training closes at s>-0.015 pre-grasp
surv = Mtr[0]&(aG[:ntr_,7]>0)&(S_all[:ntr_]>-0.015)
ee = np.where(surv)[0]//500; tt_ = np.where(surv)[0]%500
print('surviving train closes: episodes', np.unique(ee, return_counts=True))
Xs_s = allX[:ntr_][surv]
print('carton y pct', np.percentile(Xs_s[:,O['milk_pos'].start+1],[0,50,100]).round(3), 'mz pct', np.percentile(Xs_s[:,imz],[0,50,100]).round(3), 's pct', np.percentile(S_all[:ntr_][surv],[0,50,100]).round(3), 'steps', np.percentile(tt_,[0,50,100]))
# first-order importance of each L0 / L1 unit for arm output in pre+held phases
crit = np.concatenate([Mtr[0]|Mtr[1], Mtg[0]|Mtg[1]])
H0c, H1c = h0_[crit], h1_[crit]; D1 = 1-H1c**2
W2a = Worig['W2'][:7]
dev0 = H0c - m0_all
# contribution vector of unit j: W2a @ (D1 * W1[:,j]) * dev0_j ; norm averaged
imp0 = np.array([np.mean(np.linalg.norm((D1*Worig['W1'][:,j]) @ W2a.T * dev0[:,j:j+1],axis=1)) for j in range(256)])
imp1 = np.linalg.norm(W2a,axis=0)*np.abs(H1c-m1_all).mean(0)
o0_ = np.argsort(imp0); o1_ = np.argsort(imp1)
print('L0 importance: 88', imp0[88].round(4), '222', imp0[222].round(4), 'median', np.median(imp0).round(4), 'lowest', [(int(j),round(float(imp0[j]),4)) for j in o0_[:8]])
print('L1 importance: 82', imp1[82].round(4), 'median', np.median(imp1).round(4), 'lowest', [(int(j),round(float(imp1[j]),4)) for j in o1_[:8]])
```
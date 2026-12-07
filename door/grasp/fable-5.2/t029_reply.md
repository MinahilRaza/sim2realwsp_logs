HYPOTHESIS: The policy reads the gripper's state almost entirely from finger 1; with the target's weak fingers, finger 0 (the one that meets and carries the handle) behaves differently from finger 1: on entry it stalls against the handle while finger 1 opens, so the policy thinks the gripper is open and jams the arm forward; in the pull it is forced fully open while finger 1 closes on nothing, so the policy thinks the grasp is empty and pulls 20-30% less.

The lag survey shows the signal is informative but not exclusive to stuck entries. In the target, 29% of entry-phase steps have finger 0 lagging by more than 3 mm (up to 39 mm), concentrated in episodes 5, 7, 9, 14, 16 and 6, against 3.8% in training, where the larger lags also belong mostly to failing or delayed entries (episodes 9, 11, 56, 53). However, in eight successful training episodes a lag of 5-10 mm also appears for 7-28 steps late in the turn or early in the pull (handle above 1.35 rad), while both fingers are closing on the handle. A lag-triggered hold-back must therefore be limited to the period before the handle is turned, which the handle angle observation can provide. Since this correction needs a one-sided, state-limited response, it cannot be done by re-weighting the linear input layer alone and would need one hidden unit to carry it; I will check whether a first-layer unit exists whose contribution is negligible or constant so that it can take this role without disturbing the policy. I will also measure how each candidate unit's removal changes the actions on all recorded data.

```python
H0all = np.concatenate([h0_tr.reshape(-1,256), h0_tg.reshape(-1,256)],0)
Sall = np.concatenate([To.reshape(-1,64), Go.reshape(-1,64)],0)
mu0 = H0all.mean(0); sd0 = H0all.std(0)
infl = sd0*np.linalg.norm(W['W1'],axis=0)          # activation variability times outgoing weight norm
order = np.argsort(infl)
print('least influential first-layer units: unit | mean h0 | sd h0 | |W1 col| | sd*norm')
for j in order[:10]:
    print(f'  {j:4d} | {mu0[j]:+.3f} | {sd0[j]:.3f} | {np.linalg.norm(W["W1"][:,j]):.3f} | {infl[j]:.3f}')
print('median sd*norm over units', np.median(infl).round(3), ' median |W1 col|', np.median(np.linalg.norm(W['W1'],axis=0)).round(3))
# effect of freezing a unit at its mean (fold into b1) on actions over a sample of all data
rs = np.random.RandomState(0); idx = rs.choice(len(Sall), 20000, replace=False)
Ssub = Sall[idx]; base_act = np.clip(a_out(W,Ssub),-1,1)
def freeze_unit(Wd, j, value):
    W2_ = {k:v.copy() for k,v in Wd.items()}
    W2_['b1'] = W2_['b1'] + W2_['W1'][:,j]*value
    W2_['W1'][:,j] = 0.0
    return W2_
for j in order[:6]:
    Wf = freeze_unit(W, j, mu0[j])
    a = np.clip(a_out(Wf,Ssub),-1,1); dd = np.abs(a-base_act)
    print(f'unit {j}: frozen at mean -> mean|d action| {dd.mean():.4f}  q99 {np.quantile(dd.max(1),0.99):.3f}  max {dd.max():.3f}  sign flips of a7: {100*np.mean(np.sign(a[:,7])!=np.sign(base_act[:,7])):.2f}%')
```
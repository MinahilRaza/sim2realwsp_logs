HYPOTHESIS: robot0's joint controller is underdamped in the target (ζ≈0.6 vs ≈1.1, kp unchanged; robot1 unchanged); due to per-step target re-anchoring the arm responds ~1.7–1.8× more strongly per unit command and carries momentum, so robot0 overshoots and knocks/tilts the pot.

The collateral of freeing 14 units is small on average (0.03–0.06) but has a tail: 99th-percentile changes up to 0.32 and maxima up to 0.57 on some robot1 actions in rare states. Since robot1's dynamics are unchanged, I want that tail as small as possible: I re-rank the candidate units by their tail cost (99th percentile and max of |Δa| over all recorded states, with emphasis on robot1 and gripper rows) and check whether a different choice of 7+7 units reduces the worst-case collateral substantially while keeping the mean cost similar; if so I rebuild the pathway on those units.

```python
def abl_cost_vec1(m, X=Xall_, Aref=None):
    Wc = {k: W[k].copy() for k in NAMES}; Wc['b2'] = Wc['b2'] + Wc['W2'][:,m]*m1_all[m]; Wc['W2'][:,m] = 0
    d = np.abs(actions_from(Wc,X)-Aref); return d.mean(), np.quantile(d[:,7:],0.99), d[:,7:].max()
def abl_cost_vec0(k, X=Xall_, Aref=None):
    Wc = {k2: W[k2].copy() for k2 in NAMES}; Wc['b1'] = Wc['b1'] + Wc['W1'][:,k]*m0_all[k]; Wc['W1'][:,k] = 0
    d = np.abs(actions_from(Wc,X)-Aref); return d.mean(), np.quantile(d[:,7:],0.99), d[:,7:].max()
H0_all = np.tanh(Xall_@W['W0'].T + W['b0']); H1_all = np.tanh(H0_all@W['W1'].T + W['b1']); m0_all = H0_all.mean(0); m1_all = H1_all.mean(0)
Xsub = Xall_[::5]; Aref_sub = actions_from(W, Xsub)
C1 = np.array([abl_cost_vec1(m, Xsub, Aref_sub) for m in range(256)]); C0 = np.array([abl_cost_vec0(k, Xsub, Aref_sub) for k in range(256)])
print("current free1 units cost (mean, q99 robot1+grippers, max):"); print(np.c_[free1, C1[free1].round(3)])
print("current free0 units cost:"); print(np.c_[free0, C0[free0].round(3)])
# alternative ranking: combined score = mean + 0.1*q99
sc1 = C1[:,0] + 0.1*C1[:,1]; sc0 = C0[:,0] + 0.1*C0[:,1]
alt1 = np.argsort(sc1)[:7]; alt0 = np.argsort(sc0)[:7]
print("alt free1:", alt1, C1[alt1].round(3)); print("alt free0:", alt0, C0[alt0].round(3))
```
HYPOTHESIS: The target pot body is ~1.2x larger (handles 2.8 cm higher, 1.4 cm further out); the policy's feed-forward descent brings the fingertips onto the top of the handle loop earlier (while the down command is still strong) and further inboard than in training, where the hand wedges instead of sliding onto the bar as it does in training.

Candidate 3 now differs from candidate 2 only at states with finger qpos ≤ 0.031 (the t=0 bursts and closed/half-closed-finger states; no new gate-on states). But 27% of arm0's stalled target steps have qpos < 0.03, meaning the policy partially closes the gripper during long stalls — so the gripper-open condition would also suppress the float during those stretches. I need to see what the gripper does in a stalled failure (e.g. seed 0 arm0 and seed 9 arm0): the gripper command and qpos over time, and whether the closing is a brief oscillation (then cand3 only delays the float by a few steps) or a persistent closed state (then cand3 would block the recovery and I should keep candidate 2 or use a lower threshold).

```python
for e,r in [(0,0),(0,1),(9,0),(4,1),(8,0)]:
    col = 65 if r==0 else 115; acol = 7 if r==0 else 15
    gq_ = O_tg[e,:,col]; ag = A_tg_[e,:,acol]
    closed = gq_<0.030
    # runs of closed
    runs=[]; t=0
    while t<500:
        if closed[t]:
            s=t
            while t<500 and closed[t]: t+=1
            runs.append((s,t-1))
        else: t+=1
    print(f'seed {int(tg["seed"][e])} arm{r}: closed(gq<0.03) steps {int(closed.sum())}, runs (start,end):', runs[:12])
    print('   grip cmd quantiles over t>=30:', np.round(np.quantile(ag[30:],[0,0.25,0.5,0.75,1]),2), ' mean gq t>=30', np.round(gq_[30:].mean(),4), ' obs_up median', np.round(np.median(O_tg[e,30:,15 if r==0 else 18])*1000,1))
    print('   gq sample every 25 steps:', np.round(gq_[::25],3).tolist())
```
HYPOTHESIS: The target arm has a weaker joint servo (kp about 25 instead of 50) plus about 2 steps of action latency. While the force-limited handle turns slowly, the free hand orientation runs ahead of it, and the policy, reading turning progress from hand orientation (direction Dq), switches to its pull phase before the latch.

The broad checks support R1.0 as a narrow, cause-level fix that does not depend on particular episodes.

- **Training (100 episodes).** Mean |Δa| is 0.011, 0.014 and 0.028 in reach, turn and pull, and the a1-drop moves by at most 2 steps.
- **Target successes.** The a1-drop moves only 2–6 steps later.
- **Target failures.** On their recorded states a1 now stays high from about t=240 to t=418–497, through the original stall.
- **Split-half rebuild.** Building the edit from disjoint halves gives the same direction (cosine 1.000) and nearly identical weights (|Δa| 0.005). The onset recovery (0.91/0.94) and lead tolerance match.

One outlier stands out: training episode 11, a training failure that stalled at handle 0.78, has the largest training action change (0.55). If the same posture-lead mechanism caused that training failure, it is independent evidence that the diagnosis is general. If the change there is unrelated or harmful, it needs a closer look. I will check its Dq lead and a1 under the original and edited policy around its stall, then update the notes.

```python
e = 11
hq = O_tr[e,:,13]; Pt = proj(O_tr)[e]; f_e = np.c_[np.ones(500), hq, O_tr[e,:,6]]@cd
a_o = smooth(policy_act(Wo, O_tr[e])); a_e = smooth(policy_act(Wbest, O_tr[e]))
print('train ep11: t, hq, hinge, Dq resid (lead), a1 orig/edit, a4 orig/edit')
for t in range(130, 500, 30):
    print(f'{t:4d} {hq[t]:.2f} {O_tr[e,t,6]:.2f} {Pt[t]-f_e[t]:+.2f}  a1 {a_o[t,1]:+.2f}/{a_e[t,1]:+.2f}  a4 {a_o[t,4]:+.2f}/{a_e[t,4]:+.2f}')
# compare: turn-phase Dq lead in train successes vs ep11
res_tr = [ (proj(O_tr)[k][(O_tr[k,:,13]>0.5)&(O_tr[k,:,13]<1.0)] - (np.c_[np.ones(500),O_tr[k,:,13],O_tr[k,:,6]]@cd)[(O_tr[k,:,13]>0.5)&(O_tr[k,:,13]<1.0)]).mean() for k in trS]
m11 = (hq>0.5)&(hq<1.0)
print('train successes Dq resid (hq .5-1.0) mean %.2f sd %.2f; ep11 %.2f' % (np.mean(res_tr), np.std(res_tr), (Pt[m11]-f_e[m11]).mean()))
```
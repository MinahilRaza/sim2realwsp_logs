HYPOTHESIS: The target environment's gripper actuates about 3x slower (finger closing/opening ~2 mm/step instead of ~7), so the fingers are still 15-25 mm too wide when the arm starts its timed lift (no grasp, carton tipped) and the release finishes ~13 steps late (carton carried past the compartment edge).

The phase gate (A units) is very clean: +1.00 through the whole approach, flipping within about 3 steps of the arm reversal and staying at -1 through carry and release. In target states it partly returns toward the approach state about 40 steps after the open command (median 0.19), which I must check because the offset would then act on the post-release gripper command. The carry-progress gate (C units) is clean in the final approach and flips 20 to 9 steps before the open command as intended, but it leaks in the early approach in more than 10% of episodes (p90 -0.34 at 20 steps before reversal, maximum 0.0). With kappa 2 that would cancel the +0.7 closing offset exactly when pre-closing must start. I will screen all 256 h1 units with descriptive statistics for a cleaner late-carry gate (high in the last 10 steps before the open command, low throughout the approach and early hold, including worst-case episodes), and look at which of the four current units cause the leak.

```python
# state sets (train): approach k=40..3 before reversal ; early hold trv+3..t_open-25 ; late carry t_open-10..t_open ; post release t_open+10..t_open+60
S_app_, S_eh, S_late_, S_post = [], [], [], []
ep_of_app = []
for _, r in Rt.iterrows():
    e = int(np.where(D['tr']['seed'] == r.seed)[0][0]); trv = int(ls_all[(True, int(r.seed))]); to = int(r.t_open)
    ta = np.arange(max(trv-40, 1), trv-2); S_app_.append(H_tr[e, ta]); ep_of_app += [e]*len(ta)
    if to-25 > trv+3: S_eh.append(H_tr[e, trv+3:to-25])
    S_late_.append(H_tr[e, to-10:to+1]); S_post.append(H_tr[e, to+10:min(to+60, 500)])
S_app_ = np.concatenate(S_app_); S_eh = np.concatenate(S_eh); S_late_ = np.concatenate(S_late_); S_post = np.concatenate(S_post); ep_of_app = np.array(ep_of_app)
print('n states: approach %d, early hold %d, late carry %d, post %d' % (len(S_app_), len(S_eh), len(S_late_), len(S_post)))
m_app, m_eh, m_late, m_post = S_app_.mean(0), S_eh.mean(0), S_late_.mean(0), S_post.mean(0)
sgn = np.sign(m_late - m_app)
# worst-case leak in approach: 95th and 99th percentile of the signed activation (want near -1) ; purity late: 10th percentile of signed activation in late carry (want near +1)
app_q95 = np.quantile(S_app_*sgn, .95, axis=0); app_q99 = np.quantile(S_app_*sgn, .99, axis=0); eh_q90 = np.quantile(S_eh*sgn, .90, axis=0); late_q10 = np.quantile(S_late_*sgn, .10, axis=0)
score = late_q10 - np.maximum(app_q95, eh_q90)
order = np.argsort(-score)
print('unit sign  mean: app  earlyhold  late  post | app q95  app q99 | earlyhold q90 | late q10 | score | W2[7,u]')
w7row = W0d['W2'][7]
for u in order[:22]:
    print('%4d  %+d   %+.2f  %+.2f  %+.2f  %+.2f | %+.2f  %+.2f | %+.2f | %+.2f | %.2f | %+.3f' % (u, sgn[u], m_app[u]*sgn[u], m_eh[u]*sgn[u], m_late[u]*sgn[u], m_post[u]*sgn[u], app_q95[u], app_q99[u], eh_q90[u], late_q10[u], score[u], w7row[u]))
print('current C units:')
for u in C_units:
    print('%4d  %+d   %+.2f  %+.2f  %+.2f  %+.2f | %+.2f  %+.2f | %+.2f | %+.2f | %.2f | %+.3f' % (u, sgn[u], m_app[u]*sgn[u], m_eh[u]*sgn[u], m_late[u]*sgn[u], m_post[u]*sgn[u], app_q95[u], app_q99[u], eh_q90[u], late_q10[u], score[u], w7row[u]))
```
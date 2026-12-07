HYPOTHESIS: robot0's joint damping is halved in the target environment, so robot0's commanded motions are faster and less damped and its approach bumps the pot. Restoring the damping through the policy's commands is the cause-level fix, with a partial limitation for saturated commands.

There are no redundant units to merge: the largest cosine similarity between input-weight vectors is 0.44 in layer 0 and 0.22 in layer 1, and the largest activation correlation is 0.87/0.91. The network is distributed, with weight norms close to their initial scale, so re-using 14 units has a real but modest cost (mean action change ≈ 0.04). For the required comparison I need another fundamentally different fix. Candidate B strengthens what the policy reads from robot0's joint velocities by scaling the W0 columns of robot0_joint_vel by c, so that the policy's own learned velocity feedback, which is damping-like on most joints (diagonal −2 to −5), becomes stronger. To make up a −2/rad/s deficit with a mean diagonal of about −3, c ≈ 1.67; I will also test c = 1.33 and 2.0, each with s = 0.87 and alone. I will score B on the same two metrics (one-step plant mismatch, 8-step closed-loop distance) and the same action-change statistics. If B comes close to A, it would be the preferable "own computation" fix; if its cross-joint terms make it worse than A, A stays the main candidate.

```python
def build_B(c, s=1.0):
    E = {k: W[k].astype(np.float64).copy() for k in W}
    # scale normalized velocity reading: x_v -> c*x_v  (equivalent to reading v with gain c around its mean)
    E['W0'][:, 40:47] *= c
    E['W2'][0:7] *= s; E['b2'][0:7] *= s
    return {k: E[k].astype(W[k].dtype) for k in E}
def eval_cand(Wx, name):
    line = '%-16s' % name
    for lab_, d in [('train', tr), ('target', tg)]:
        line += ' %s v-mis %.4f' % (lab_, plant_mismatch(Wx, d)[1])
    for lab_, OB in [('train', OBS_free_tr), ('target', OBS_free_tg)]:
        Mref = closed_loop_M(*JC[(lab_,'orig')], kd=14.14); Jx = jac_robot0(Wx, OB)[:3]
        line += ' | %s qv8 tgt %.3f trn %.3f' % (lab_, np.median(mdist_qv(closed_loop_M(*Jx, kd=7.07),Mref,8)), np.median(mdist_qv(closed_loop_M(*Jx, kd=14.14),Mref,8)))
    o = tg['obs'].reshape(-1,119); dA = np.abs(act(Wx,o)-act(W,o))
    line += ' | tgt mean|dA| r0arm %.3f grip0 %.3f r1 %.3f' % (dA[:,0:7].mean(), dA[:,7].mean(), dA[:,8:16].mean())
    print(line)
eval_cand(W, 'orig')
eval_cand(A, 'A s.87 K2')
for c in [1.33, 1.67, 2.0]:
    eval_cand(build_B(c), 'B c=%.2f' % c)
    eval_cand(build_B(c, 0.87), 'B c=%.2f s.87' % c)
# Jv diag after B c=1.67 for reference
Jb = jac_robot0(build_B(1.67), OBS_free_tg)
print('B c=1.67 mean Jv (target free, unsat rows) diag:', np.round(np.array([Jb[1][:, j, j][np.abs(Jb[3][:,j])<1].mean() for j in range(7)]),2))
```
HYPOTHESIS: The target controller is weaker and delayed (kp ≈ 20 vs 50, 2-step action delay), so the arm runs at ~0.72× speed; the policy reads joint velocity as a progress/phase cue for both its gripper and arm commands, so in the target it mis-times the grasp (fingers pre-close too early and too far, toppling or missing the carton) and commands the arm as if it were further behind in the sequence.

The joint-command analysis shows the velocity input is not a damping term but a sequencing cue: own-velocity sensitivities are mixed in sign (j1 +0.43, j0 −0.28, j4 −0.23 per normalised unit), and the rescale changes approach-phase joint commands by a mean |Δa| of 0.29 with no braking bias (51% opposing velocity). So the rescale reinterprets the whole sequence, not only the gripper, and I must check that this reinterpretation is correct for the arm too. The decisive offline test: for each target approach state, find geometrically matched training states (same eef/carton/joint positions, where velocities are training-scale) and compare the original policy's actions there (the "intended" action at that geometry) with (a) the original policy's action on the target state and (b) the edited policy's action on the target state. If the edit is right, (b) should be closer to the intended action than (a), for the joint commands as well as the gripper sign; if (b) is further away, the rescale should be restricted to the gripper pathway.

```python
from sklearn.neighbors import NearestNeighbors
feat_idx = np.r_[49:52, 7:10, 14:21]
def feats(obs): return (obs[..., feat_idx]-mu[feat_idx])/sd[feat_idx]
m_tr = bg_tr.copy(); m_tg = bg_tg & (gq_tg>0.036)   # clean target approach states (fingers still open)
Ftr = feats(tr['obs'][m_tr]); Atr = a_tr_o[m_tr]
Ftg = feats(tg['obs'][m_tg]); Atg_o = a_tg_o[m_tg]; Atg_e = a_tg_e[m_tg]
nn = NearestNeighbors(n_neighbors=10).fit(Ftr)
dist, ind = nn.kneighbors(Ftg)
good = dist.mean(1) < np.percentile(dist.mean(1), 70)   # keep well-matched target states
A_int = Atr[ind].mean(1)      # intended action (mean over 10 geometric neighbours)
sgn_int = np.sign(Atr[ind][:,:,7]).mean(1)   # mean gripper sign in neighbours
print('target clean approach states', m_tg.sum(), ' well matched', good.sum(), ' median match dist', np.median(dist.mean(1)[good]).round(3))
e_o = np.abs(Atg_o[good,:7]-A_int[good,:7]).mean(0); e_e = np.abs(Atg_e[good,:7]-A_int[good,:7]).mean(0)
print('joint |a - intended| per joint  orig:', e_o.round(3), ' mean', e_o.mean().round(3))
print('                                edit:', e_e.round(3), ' mean', e_e.mean().round(3))
print('gripper: P(a7>0) orig %.2f edit %.2f intended (neighbour mean P) %.2f'%((Atg_o[good,7]>0).mean(), (Atg_e[good,7]>0).mean(), ((sgn_int[good]+1)/2).mean()))
# agreement of gripper sign with neighbour-majority sign
maj = sgn_int[good]>0
print('gripper sign agrees with neighbour majority: orig %.2f edit %.2f'%(((Atg_o[good,7]>0)==maj).mean(), ((Atg_e[good,7]>0)==maj).mean()))
# same check for scale 1.6 and 2.0 for comparison, and the train->train sanity (mimic): train states with vel*0.72 vs own intended
for s in [1.2,1.6,2.0]:
    Ae = acts(make_W(s), tg['obs'])[m_tg]
    print(f's={s}: joint err {np.abs(Ae[good,:7]-A_int[good,:7]).mean():.3f}  grip agree {((Ae[good,7]>0)==maj).mean():.2f}  P(close) {(Ae[good,7]>0).mean():.2f}')
# per-episode breakdown of joint error improvement
ep_idx = np.repeat(np.arange(20)[:,None],500,1)[m_tg][good]
imp = [(np.abs(Atg_o[good][ep_idx==e,:7]-A_int[good][ep_idx==e,:7]).mean(), np.abs(Atg_e[good][ep_idx==e,:7]-A_int[good][ep_idx==e,:7]).mean()) for e in range(20)]
print('per-episode joint err orig->edit:', [f'{a:.2f}->{b:.2f}' for a,b in imp])
```
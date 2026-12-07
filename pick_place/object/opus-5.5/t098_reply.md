HYPOTHESIS: The target carton is about 3.7 cm shorter, with its centre 1.85 cm lower. The policy closes its gripper at the absolute hand height it learned for the 16 cm carton, which is at or above the short carton's top, so it grasps air or tips the carton.

The sweep gives a principled set point. The network passes only about 72% of a perceived hand-height shift into its close depth, and a 3.7 cm shift moves the first close only 2.1 cm. At Delta = 5.0 cm the realised shift of the target close depth is +3.6 cm (median 0.1 → 3.7 cm below the top), which matches the measured 3.7 cm drop of the carton top. It also restores the training-environment depth distribution: shallow-or-above fraction 0.22 vs 0.25 in train, median 3.7 vs 3.2 cm. The carton-centre shift stays at the measured 1.85 cm; setting s = Delta/2 instead was worse (P^ 0.70).

The F2+F1 combination brings back the release problem (over-compartment 0.95 → 0.71), so it is rejected. Before saving, I run a frame-level check on recorded pre-grasp frames from all target and training episodes. Near and above the carton top, the edited policy should command closing less often than the original; well below the top it should still close. I also check that shallow, above-top target frames from the failing episodes are no longer closing frames. If that holds, I save F2 (Delta 0.050, s 0.0185), confirm the saved tensors reproduce the edit, and back it up.

```python
DH_SEL, S_SEL = 0.050, 0.0185
W_sel = build_F2(W_orig, dq=dq_mn.mean(0)*DH_SEL/0.01, dzh=DH_SEL, dzm=S_SEL)
def close_prob_by_depth(D, top_fn):
    O=D['obs']; P=D['phases']; rows=[]
    for i in range(O.shape[0]):
        g=np.where(P[i,:,1])[0]; tg_=g[0] if len(g) else 500
        o=O[i,5:tg_]; 
        if len(o)==0: continue
        dep = top_fn(O[i,5,9]) - o[:,51]; near = np.linalg.norm(o[:,49:51]-o[:,7:9],axis=1) < 0.03
        m = near & (o[:,60] > 0.03)   # hand over carton, fingers still open
        rows.append(np.c_[dep[m], policy_act(W_orig,o[m])[:,7], policy_act(W_sel,o[m])[:,7]])
    R_=np.concatenate(rows); b=np.digitize(R_[:,0],[-0.02,0,0.02,0.04])
    return ' | '.join(f"{lab}: n {int((b==k).sum())} close-cmd orig {np.mean(R_[b==k,1]>0):.2f} edit {np.mean(R_[b==k,2]>0):.2f}" for k,lab in enumerate(['>2cm above','0-2 above','0-2 below','2-4 below','>4 below']) if (b==k).any())
print('TARGET:', close_prob_by_depth(tg, top_of)); print('TRAIN :', close_prob_by_depth(tr, top_of))
for k in ['W0','b0']: save_edit(k, W_sel[k])
print('edited:', edited()); Wcur = current_weights()
print('saved == W_sel:', all(np.allclose(Wcur[k], W_sel[k]) for k in NAMES), '| untouched W1..b2 equal orig:', all(np.array_equal(Wcur[k], W_orig[k]) for k in ['W1','b1','W2','b2']))
import shutil; shutil.copytree('/work/edited', '/work/best_1', dirs_exist_ok=True); print(os.listdir('/work/best_1'))
```
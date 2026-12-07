HYPOTHESIS: The target carton is about 3.7 cm shorter, with its centre 1.85 cm lower. The policy closes its gripper at the absolute hand height it learned for the 16 cm carton, which is at or above the short carton's top, so it grasps air or tips the carton.

The edit is saved: only W0 and b0 changed, with a shift of 5.0 cm perceived hand height and 1.85 cm perceived carton centre. The saved tensors equal the computed edit and a backup is in /work/best_1. The frame-level check did not show what I predicted. On recorded frames over the carton, the probability of a close command barely changes: 0.55 → 0.50 at 0-2 cm above the top, 0.69 → 0.63 at 0-2 cm below. This agrees with the earlier finding that the close decision is driven by the arm's joint velocity and gripper feedback rather than by perceived height.

So the surrogate's deeper grasps must come through the arm pathway: the policy commands more descent, so the hand is lower when its velocity-timed close happens. I will test this directly on recorded pre-grasp frames by comparing commanded eef vertical displacement, which should be more negative under the edit, and the joint-6 velocity it produces. I will also run a robustness check on perturbed initial states (extra joint noise and shifted carton positions in the surrogate) for base and edit in target geometry. If the commanded descent is not deeper, the surrogate's effect is suspect and I must revisit.

```python
def vz_by_depth(D):
    O=D['obs']; P=D['phases']; rows=[]
    for i in range(O.shape[0]):
        g=np.where(P[i,:,1])[0]; tg_=g[0] if len(g) else 500
        o=O[i,5:tg_]
        if len(o)==0: continue
        dep = top_of(O[i,5,9]) - o[:,51]; m = (np.linalg.norm(o[:,49:51]-o[:,7:9],axis=1) < 0.03) & (o[:,60] > 0.03)
        if m.sum()==0: continue
        vo = cmd_disp(o[m], policy_act(W_orig,o[m]))[:,2]; ve = cmd_disp(o[m], policy_act(W_sel,o[m]))[:,2]
        rows.append(np.c_[dep[m], vo, ve])
    R_=np.concatenate(rows); b=np.digitize(R_[:,0],[-0.02,0,0.02,0.04])
    return ' | '.join(f"{lab}: cmd dz orig {1000*R_[b==k,1].mean():+.1f}mm edit {1000*R_[b==k,2].mean():+.1f}mm" for k,lab in enumerate(['>2 above','0-2 above','0-2 below','2-4 below','>4 below']) if (b==k).any())
print('TARGET:', vz_by_depth(tg)); print('TRAIN :', vz_by_depth(tr))
# robustness: perturbed initial states in target geometry
rng = np.random.default_rng(0)
def perturb(O, jn=0.02, dxy=0.03):
    Op = O.copy(); E = O.shape[0]
    dq0 = rng.normal(0, jn, (E,7)); Op[:,:,14:21] += dq0[:,None]
    Op[:,:,21:28] = np.cos(Op[:,:,14:21]); Op[:,:,28:35] = np.sin(Op[:,:,14:21])
    p_, R_ = fk_pos(Op[:,5,14:21]); Op[:,5,49:52] = p_
    Op[:,5,7:9] += rng.uniform(-dxy, dxy, (E,2))
    return Op
for rep in range(2):
    Op = perturb(Oo)
    out = []
    for lab, Wc in [('base', W_orig), ('F2 .050', W_sel), ('F2 .037', build_F2(W_orig))]:
        res = surrogate2(Wc, Op, Oa, 5, 190, TOP_TG, dz_milk=-0.0185); d = res[:,1]; dd = np.where(np.isnan(d), -1, d)
        out.append(f"{lab}: P^ {ptab_tg(d).mean():.2f} shallow {(dd<0.02).mean():.2f} med {100*np.nanmedian(d):.1f}cm never {np.isnan(d).mean():.2f}")
    print('perturbed rep', rep, ' | '.join(out))
```
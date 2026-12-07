HYPOTHESIS: The target carton is about 3.7 cm shorter, with its centre 1.85 cm lower. The policy closes its gripper at the absolute hand height it learned for the 16 cm carton, which is at or above the short carton's top, so it grasps air or tips the carton.

The old FK helper fk_eef fails because its calibration variable `sol` was overwritten later, so I switch to the batched FK fk_pos (cell 48, the one the surrogate uses). The checks are the same. First, on recorded pre-grasp frames over the carton, the edited policy should command more downward eef displacement than the original, especially at and just below the carton top; that would confirm the mechanism runs through the arm pathway. Second, on perturbed initial states (extra joint noise 0.02 rad, carton xy ±3 cm) in target geometry, the edit should keep its advantage over the base policy.

```python
def cmdz(o, a): q=o[:,14:21]; return fk_pos(q+0.05*np.clip(a[:,:7],-1,1))[0][:,2]-fk_pos(q)[0][:,2]
def vz_by_depth(D):
    O=D['obs']; P=D['phases']; rows=[]
    for i in range(O.shape[0]):
        g=np.where(P[i,:,1])[0]; tg_=g[0] if len(g) else 500
        o=O[i,5:tg_]
        if len(o)==0: continue
        dep = top_of(O[i,5,9]) - o[:,51]; m = (np.linalg.norm(o[:,49:51]-o[:,7:9],axis=1) < 0.03) & (o[:,60] > 0.03)
        if m.sum()==0: continue
        rows.append(np.c_[dep[m], cmdz(o[m], policy_act(W_orig,o[m])), cmdz(o[m], policy_act(W_sel,o[m])), o[m,40]])
    R_=np.concatenate(rows); b=np.digitize(R_[:,0],[-0.02,0,0.02,0.04])
    return ' | '.join(f"{lab}: n{int((b==k).sum())} dz orig {1000*R_[b==k,1].mean():+.1f}mm edit {1000*R_[b==k,2].mean():+.1f}mm" for k,lab in enumerate(['>2 above','0-2 above','0-2 below','2-4 below','>4 below']) if (b==k).any())
print('TARGET:', vz_by_depth(tg)); print('TRAIN :', vz_by_depth(tr))
rng = np.random.default_rng(0)
def perturb(O, jn=0.02, dxy=0.03):
    Op = O.copy(); E = O.shape[0]
    dq0 = rng.normal(0, jn, (E,7)); Op[:,:,14:21] += dq0[:,None]
    Op[:,:,21:28] = np.cos(Op[:,:,14:21]); Op[:,:,28:35] = np.sin(Op[:,:,14:21])
    Op[:,5,49:52] = fk_pos(Op[:,5,14:21])[0]
    Op[:,5,7:9] += rng.uniform(-dxy, dxy, (E,2))
    return Op
for rep in range(2):
    Op = perturb(Oo); out = []
    for lab, Wc in [('base', W_orig), ('F2 .050', W_sel), ('F2 .037', build_F2(W_orig))]:
        res = surrogate2(Wc, Op, Oa, 5, 190, TOP_TG, dz_milk=-0.0185); d = res[:,1]; dd = np.where(np.isnan(d), -1, d)
        out.append(f"{lab}: P^ {ptab_tg(d).mean():.2f} shallow {(dd<0.02).mean():.2f} med {100*np.nanmedian(d):.1f}cm hd {1000*np.nanmedian(res[:,2]):.0f}mm")
    print('perturbed rep', rep, ' | '.join(out))
```
HYPOTHESIS: In the target environment robot0's gripper opens and closes about 0.53x as fast as in training, while its arm schedule (lift and inward pull) keeps its training timing; robot0 therefore starts moving while its fingers are still closing, and the grasp slips or loads off-centre.

Run 42 shows three things:
- **Peak free-closing speed confirms the slowdown.** The gap velocity's p10 is -0.127 m/s in training but only -0.077 m/s in the target. The medians are similar because they include contact and settling.
- **F2 brakes the arms unevenly.** Scaling the finger-velocity inputs by k = 1.9 reduces robot0's upward drive during the closing window from 0.48 to 0.27 mm/step, but robot1's only from 0.40 to 0.37. F2 therefore makes the two arms move out of step, which risks tilting the pot.
- **F1 restores the training timing.** It closes earlier instead of moving later. Its size has a physical rationale: the extra closing time is about (1/0.53 - 1) × 6-7 steps ≈ 5-6 steps, and the a7 pre-activation rises at about 0.09 per step, so the bias should be about 0.5.

To check F1 offline, I will run a gripper-only semi-closed loop. On each recorded episode, I replace robot0's finger readings with my fitted ramp-and-lag gripper model (training r = 0.211, α = 0.318; target r = 0.111, α = 0.263), driven by the edited network's own a7. First I validate the model against the recorded target gaps. Then I compare when the gap reaches 0.035 m relative to the pot-lift onset, and the grip-site distance at that moment.

F1 is supported if, with the bias, the target's closing time relative to lift moves back to the training distribution without closing at much larger d0. It is refuted otherwise.

```python
def sim_gripper(W, O, r, alpha, use_model_obs=True):
    """semi-closed loop: robot0 finger obs replaced by ramp model driven by network a7 (contact ignored); returns sim gap [E,T], a7 [E,T]"""
    E,T,_=O.shape; c=np.full(E,-1.0); s=O[:,0,65].copy(); gaps=np.zeros((E,T)); a7s=np.zeros((E,T)); vprev=np.zeros(E)
    for t in range(T):
        o=O[:,t].copy()
        if use_model_obs:
            o[:,65]=s; o[:,66]=-s; o[:,67]=vprev; o[:,68]=-vprev
        a7=pre_out(W,o[:,None,:])[:,0,7]; a7s[:,t]=a7
        c=np.clip(c+r*np.sign(a7),-1,1); tgt=0.02*(1-c); s_new=s+alpha*(tgt-s); vprev=(s_new-s)/0.05; s=s_new; gaps[:,t]=2*s
    return gaps,a7s
def first_below(g, thr, start=0):
    out=np.full(g.shape[0],-1)
    for e in range(g.shape[0]):
        idx=np.where(g[e,start:]<thr)[0]; out[e]=idx[0]+start if len(idx) else -1
    return out
lift_tg=tg['phase_first_step'][:,4]; lift_tr=tr['phase_first_step'][:,4]
rec_gap_tg=gap(obs_tg); rec_gap_tr=gap(obs_tr)
# model validation (orig weights): sim vs recorded gap before contact
g_sim_tg,_=sim_gripper(W_orig,obs_tg,0.111,0.263); g_sim_tr,_=sim_gripper(W_orig,obs_tr,0.211,0.318)
for nm,gs,gr in [('target',g_sim_tg,rec_gap_tg),('train',g_sim_tr,rec_gap_tr)]:
    m=gr[:,1:]>0.04  # before contact roughly
    print(nm,'model |err| gap (gap>0.04):', np.abs(gs[:,:-1][m]-gr[:,1:][m]).mean().round(4))
    t_rec=first_below(gr,0.035,5); t_sim=first_below(gs,0.035,5)
    print(nm,' t(gap<0.035) recorded vs sim (first 10):', t_rec[:10]-1, t_sim[:10])
seeds_tg=tg['seed']
res={}
for dlt in [0.0,0.25,0.5,0.75]:
    W={k:v.copy() for k,v in W_orig.items()}; W['b2'][7]+=dlt
    gtg,_=sim_gripper(W,obs_tg,0.111,0.263); gtr,_=sim_gripper(W,obs_tr,0.211,0.318)
    ttg=first_below(gtg,0.035,5); ttr=first_below(gtr,0.035,5)
    rel_tg=ttg-lift_tg; rel_tr=ttr-lift_tr; okg=(ttg>=0)&(lift_tg>=0); okr=(ttr>=0)&(lift_tr>=0)
    d0_tg=d0of(obs_tg)[np.where(okg)[0],ttg[okg]]; d0_tr=d0of(obs_tr)[np.where(okr)[0],ttr[okr]]
    res[dlt]=(rel_tg,ttg)
    print(f'delta={dlt}: TARGET t(gap<.035)-lift med {np.median(rel_tg[okg]):.1f} p10/p90 {np.percentile(rel_tg[okg],10):.1f}/{np.percentile(rel_tg[okg],90):.1f}, d0 there med {np.median(d0_tg):.3f} p90 {np.percentile(d0_tg,90):.3f}'
          f' | TRAIN rel med {np.median(rel_tr[okr]):.1f} p10/p90 {np.percentile(rel_tr[okr],10):.1f}/{np.percentile(rel_tr[okr],90):.1f}, d0 med {np.median(d0_tr):.3f} p90 {np.percentile(d0_tr,90):.3f}')
print('per target seed (seed, success, lift, rel@0, rel@0.5):')
print(np.c_[seeds_tg, tg['success'], lift_tg, res[0.0][0], res[0.5][0]])
```
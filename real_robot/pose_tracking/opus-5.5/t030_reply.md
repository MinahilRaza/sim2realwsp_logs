HYPOTHESIS: The near-goal 4–5 Hz oscillation comes from too much high-frequency feedback gain in the policy's velocity pathways for the robot's command path. In addition, the real gripper joint f1x (uncontrolled) rattles by ~10 mrad with velocity spikes up to ±1 rad/s, which never happened in training (std 0.03 rad/s). The policy reads f1x velocity with a large gain into wr1, so it injects large wrist-roll command kicks.

The gripper check shows the robot's f1x signal is real small motion, not pure sensor noise. The position jumps by 5–12 mrad within one or two steps and back, i.e. backlash or rattle of a compliant gripper. It is quiet at the start of the first rollout after a still phase (qd std 0.02 rad/s), but shows ±0.3–1 rad/s spikes in the other rollouts during approach and hold. In training it is only ±0.05 rad/s noise. With sensitivity 0.24 (normalized wr1 action per rad/s), a 0.6 rad/s spike moves the wr1 command by ~0.4 rad. Next I will decompose the action fluctuations at target hold states into contributions from each input group, by multiplying each local Jacobian column by the input's deviation from its mean. Groups: arm q, arm qd (6 joints), f1x qd, f1x q, tip_vel, err5, action history. If f1x qd contributes a substantial share of the wr1 command variance, zeroing its read-out is a targeted, cause-based edit that leaves training behaviour unchanged.

```python
def group_cols():
    g={'arm_q6':[], 'f1x_q':[], 'arm_qd6':[], 'f1x_qd':[], 'tip_vel':[], 'err5':[], 'target_b':[], 'act_hist':list(range(150,240)), 'base':list(range(0,12))}
    for h in range(6):
        s=F[f'hist{h}_arm_q_rel'].start; g['arm_q6']+=list(range(s,s+6)); g['f1x_q'].append(s+6)
        s=F[f'hist{h}_arm_qd'].start; g['arm_qd6']+=list(range(s,s+6)); g['f1x_qd'].append(s+6)
        g['tip_vel']+=list(range(F[f'hist{h}_tip_vel'].start,F[f'hist{h}_tip_vel'].stop))
        g['err5']+=list(range(F[f'hist{h}_err5'].start,F[f'hist{h}_err5'].stop))
        g['target_b']+=list(range(F[f'hist{h}_target_b'].start,F[f'hist{h}_target_b'].stop))
    return {k:np.array(v) for k,v in g.items()}
GC=group_cols()
def contrib_var(D, es, Wd=W_orig):
    res={k:[] for k in GC}; tot=[]
    for e in es:
        L=int(D['length'][e]); d,v=dist_speed(D,e)
        if not (d<0.05).any(): continue
        n0=int(np.argmax(d<0.05))+10; idx=np.arange(n0,L,2); S=D['obs'][e,idx]
        Jx=jac_W(Wd,S)
        dev=S-S.mean(0)
        for k,c in GC.items():
            res[k].append(np.einsum('nij,nj->ni',Jx[:,:6][:,:,c],dev[:,c]))
        tot.append(policy_forward(Wd,S)[-1][:,:6])
    out={k:np.concatenate(v).std(0) for k,v in res.items()}
    return out, np.concatenate(tot).std(0)
cv_tg, tot_tg = contrib_var(tg,[1,2,5,6,9,10])
cv_tr, tot_tr = contrib_var(tr,[1,2,3,4,5,6,7,8])
print('std of action contribution per group (normalized action units) [sh0 sh1 el0 el1 wr0 wr1]')
for k in GC: print(f'{k:9s} TG', np.round(cv_tg[k],3), '  TR', np.round(cv_tr[k],3))
print('actual action std  TG', np.round(tot_tg,3), '  TR', np.round(tot_tr,3))
```
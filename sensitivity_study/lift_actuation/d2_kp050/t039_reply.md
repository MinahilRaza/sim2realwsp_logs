HYPOTHESIS: The 2-step action delay destabilises the policy's arm feedback loops (oscillatory mode |λ| ≈ 1.05-1.08 at about 0.1 cycles/step in the target); the resulting arm wobble, through the joint_vel → gripper pathway, triggers early close flickers (grasp too high) and "open" runs during hold (slips and drops). The cause-level remedy is to reduce how strongly the policy acts on the arm, which restores the stability margin the delay removed, while the policy's set points are unchanged.

The model-based Smith predictor failed badly even though its estimate of the currently applied action from (joint_acc, joint_vel) is accurate (corr 0.975-0.998): assuming the two pending actions equal the current one turns the loop into high gain (target oscillatory |λ| 1.31, high band 1.26). So both anticipation designs, constant-velocity and model-based, are destabilising here, because the pending actions are unobservable. Gain reduction is the only family the model says works. A uniform output scaling also has a useful property: it leaves every equilibrium of the policy unchanged (a = k·(W2h + b2) = 0 at the same states), so hold height, grasp location and other set points are kept and only the convergence speed changes. To choose k from evidence rather than a single median, I'll evaluate k ∈ {0.8, 0.7, 0.6, 0.5} on more states, including the grasp phase. For each I'll report the median oscillatory |λ| and the fraction of states with |λ| > 1 for the target plant, and the high-frequency band, and also report the training plant.

```python
def phase_states3(d, eps):
    S={'approach':[],'grasp':[],'hold':[]}
    for e in eps:
        o=d['obs'][e].astype(np.float64); z=o[:,2]; dist=np.linalg.norm(o[:,7:10],axis=1)
        tn=np.argmax(dist<0.03) if (dist<0.03).any() else 300
        tl=np.argmax(z>0.84) if (z>0.84).any() else 300
        S['approach'].append(o[10:tn]); S['grasp'].append(o[tn:tl]); S['hold'].append(o[tl+30:])
    return {k:np.concatenate(v) for k,v in S.items()}
S3=phase_states3(tg,range(20))
def eval_bands_full(W, S, phase, plants_, nsamp=80, seed=5):
    idx=np.random.default_rng(seed).choice(len(S),min(nsamp,len(S)),replace=False); out={k:[] for k in plants_}
    for i in idx:
        o=S[i]; Cq,Cv,Ca=C_matrices(o,'hold' if phase=='hold' else 'approach')
        Jq=policy_jac_dirs(W,o,Cq,1e-3); Jv=policy_jac_dirs(W,o,Cv,1e-3); Ja=policy_jac_dirs(W,o,Ca,1e-2)
        for k,(kp,kd,c,d) in plants_.items(): out[k].append(band_modes(np.linalg.eigvals(closed_loop(Jq,Jv,Ja,kp,kd,c,d))))
    res={}
    for k,v in out.items():
        v=np.array(v); res[k]=dict(osc_med=np.median(v[:,1]).round(3), osc_frac_gt1=(v[:,1]>1).mean().round(2), high_med=np.median(v[:,2]).round(3), high_frac_gt1=(v[:,2]>1).mean().round(2))
    return res
rows=[]
for kscale in [1.0,0.8,0.7,0.6,0.5]:
    W=scale_out(Worig,kscale)
    for ph in ['approach','grasp','hold']:
        r=eval_bands_full(W,S3[ph],ph,pl)
        rows.append(dict(k=kscale,phase=ph,**{f'tg_{a}':b for a,b in r['target'].items()},**{f'tr_{a}':b for a,b in r['train'].items()}))
print(pd.DataFrame(rows).to_string())
```
HYPOTHESIS: the target's reduced arm stiffness and 2-step delay mean the policy's commands under-act and arrive late, and in the target the policy's output varies much more over a 2-step horizon than in training; so the delay (anticipation) and the strength of the response are both worth correcting.

In the target, the policy's output changes by 0.13-0.24 per joint over 2 steps against 0.05-0.08 in training, and the change keeps growing with the horizon, so the delay matters in terms of what the policy will want by the time the command takes effect. Simply leading joint_pos by the velocity barely changes the output (0.004), so joint_pos is not what the policy reads. To design an anticipation edit I need to know which input channels the policy actually responds to. I'll compute central finite-difference sensitivities of the outputs to each observation channel, as counterfactual forward passes, scaled by each channel's typical standard deviation across the data (sampling states from training and target), to find the dominant input pathways.

```python
rng=np.random.default_rng(0)
allO = np.concatenate([O_tr.reshape(-1,64), O_tg.reshape(-1,64)])
idx = rng.choice(len(allO), 3000, replace=False); S = allO[idx]
sd = allO.std(0)
def fd_sens(S, eps_frac=0.05):
    base = None; sens=np.zeros((8,64))
    for j in range(64):
        h = max(sd[j]*eps_frac,1e-9)
        Sp=S.copy(); Sp[:,j]+=h; Sm=S.copy(); Sm[:,j]-=h
        op=policy_forward(W,Sp)[5]; om=policy_forward(W,Sm)[5]
        d=(op-om)/(2*h)   # per raw unit
        sens[:,j]=np.abs(d*sd[j]).mean(0)   # effect of 1 std
    return sens
sens=fd_sens(S)
names=[]
for n,sl in OBS_FIELDS.items():
    for k in range(sl.stop-sl.start): names.append(f'{n}[{k}]')
tot=sens[:7].sum(0)
order=np.argsort(-tot)[:30]
print('top-30 inputs by summed |d a_{0..6}| per 1-sigma:')
for j in order: print(f'{names[j]:22s} sd={sd[j]:.4f} sens per joint', sens[:7,j].round(3), ' grip', sens[7,j].round(3))
print('group totals:')
for n,sl in OBS_FIELDS.items(): print(f'{n:18s}', sens[:7,sl].sum().round(3))
```
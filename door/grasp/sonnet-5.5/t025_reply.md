HYPOTHESIS: in the target the end-state grasp is geometrically different (finger 1 pinned at 0.04, hand 1.3 cm further along y, handle slightly sprung back), and the policy responds to these shifted inputs by pulling less hard at the end (|a| 1.05 against 1.24) and closing less (a7 0.39 against 0.57). The door then settles lower, and in marginal episodes it falls under 0.3. In training, a third of the episodes already sit below 0.395 and some at 0.33, so there is little margin.

I'll test this directly with counterfactual forward passes on the recorded target end-phase observations (t ≥ 400, opened episodes). I replace groups of inputs with their training end-phase values (finger positions; hand–handle offset; both) and see whether the action returns to the training pattern. That isolates which inputs make the policy pull less.

```python
Wd={n:load_original(n) for n in NAMES}
def act(W,obs): return policy_act(W,obs)
# target end-phase obs
eps_open_tg=[i for i in range(20) if E_tg.hinge[i]>0.2]
Ot=np.concatenate([O_tg[i,400:500] for i in eps_open_tg]); 
eps_open_tr=[i for i in range(100) if E_tr.hinge[i]>0.2]
Or=np.concatenate([O_tr[i,400:500] for i in eps_open_tr])
a_t=act(Wd,Ot); a_r=act(Wd,Or)
print("recorded-check target:", np.abs(a_t-np.concatenate([A_tg[i,400:500] for i in eps_open_tg])).max())
def summ(a): return dict(arm_norm=np.linalg.norm(a[:,:7],axis=1).mean().round(3), a7=a[:,7].mean().round(3), arm_mean=np.round(a[:,:7].mean(0),2).tolist())
print("train end:",summ(a_r)); print("target end:",summ(a_t))
mu=Or.mean(0)  # train end-phase mean obs
def cf(O,idx_list,vals=mu):
    O2=O.copy()
    for s in idx_list: O2[:,s]=vals[s]
    return O2
variants={'finger pos (60,61)':[slice(60,62)],'finger vel (62,63)':[slice(62,64)],'handle_to_eef':[slice(10,13)],'h2e+d2e+eef':[slice(10,13),slice(7,10),slice(49,52)],
 'handle_qpos':[slice(13,14)],'hinge':[slice(6,7)],'fingers+h2e':[slice(60,64),slice(10,13)],'all gripper+h2e+d2e+eef+handle_q':[slice(60,64),slice(10,13),slice(7,10),slice(49,52),slice(13,14)],
 'joint stuff':[slice(14,49)],'eef_quat':[slice(52,60)]}
for k,v in variants.items():
    a=act(Wd,cf(Ot,v)); print(f"{k:35s}",summ(a)['arm_norm'],summ(a)['a7'])
```
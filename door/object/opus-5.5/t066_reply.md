HYPOTHESIS: The target handle has a return spring (with stiction) that the training handle lacks, so the lever no longer lodges between the fingers and props them open. The policy's gripper loop then settles the fingers near its own set point (about 0.019 m per finger), and its width-gated turning drive collapses.

A global gripper-bias shift does not change arm actions in any fixed state, as expected; it acts only through the finger width it produces. It does, however, change the gripper's sign pattern in every phase. At a -0.6 shift the approach phase goes from 79% to 17% closing commands, so the fingers would no longer close during the approach as they do in training. The pull and hold phases would also stop closing on the lever. Because the steady-state width is set by where the gripper command crosses zero, any useful fix has to act on the gripper output row, and the safest version raises the set point only while the handle is being turned.

I will look for hidden-layer units the policy already uses to represent the turning phase: active when the handle is turned and the latch is still closed, and quiet in approach and engagement. Routing them to the gripper output would raise the set point only in that phase. If clean, phase-specific units exist, a gated output-pathway edit is feasible; if turning is represented only diffusely, I will fall back to a mild global bias shift or to an explicit gate on handle angle.

```python
def acts(Wd,X):
    r=policy_forward(Wd,X); return r[2], r[4]
phase_sets={}
for p in ['approach','engage','turn','pull','open']:
    X=otr[lab_tr==p]; X=X[np.random.default_rng(2).choice(len(X),min(2000,len(X)),replace=False)]; phase_sets[p]=X
H1={p:acts(W0,X)[1] for p,X in phase_sets.items()}; H0={p:acts(W0,X)[0] for p,X in phase_sets.items()}
Htg_turn0, Htg_turn1 = acts(W0, Xtg)
for layer,H,Ht in [('h1',H1,Htg_turn1),('h0',H0,Htg_turn0)]:
    mu={p:H[p].mean(0) for p in H}; sd={p:H[p].std(0) for p in H}
    sep = (mu['turn'] - np.maximum(mu['approach'],mu['engage'])) / (sd['turn']+sd['approach']+sd['engage']+1e-3)
    sepn = (np.minimum(mu['approach'],mu['engage']) - mu['turn']) / (sd['turn']+sd['approach']+sd['engage']+1e-3)
    for nm,sc in [('turn-high',sep),('turn-low',sepn)]:
        top=np.argsort(-sc)[:6]
        print(layer,nm,[(int(j), round(float(sc[j]),2), 'ap',round(float(mu['approach'][j]),2),'en',round(float(mu['engage'][j]),2),'tu',round(float(mu['turn'][j]),2),'tgT',round(float(Ht[:,j].mean()),2),'pu',round(float(mu['pull'][j]),2),'op',round(float(mu['open'][j]),2)) for j in top])
```
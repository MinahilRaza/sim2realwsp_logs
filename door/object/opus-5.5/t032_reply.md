HYPOTHESIS: Lower gripper–handle friction in the target. The policy's turning mode is gated by wide finger opening, which in training is held passively by the friction-locked lever. In the target the policy's mixed-sign gripper commands (≈50% a7 > 0 while turning) let the fingers drift closed (median 1.8 vs 3.4 cm), so the hand loses the lever and the network stops pressing.

By phase, the gripper command already separates naturally. While turning it is balanced (median ≈ 0, 49–51% positive); while pulling it is clearly positive (median 0.54 in training, 95% > 0); during approach it is slightly negative-to-mixed. So a negative shift of the gripper output, e.g. −0.3, would make turning ~65% "open" while keeping pulling ~70% "close". But it would also open the fingers during approach, and the network might misread wide fingers there as "holding" and press too early. Before choosing between a gripper-output edit and an input-side edit, I'll run two counterfactuals over all recorded states with gripper_qpos set to the training turning median (±0.0344). First, for target turning states: do the commanded lever-frame forces recover to training levels? Second, for approach states: how much do the arm actions change? A large recovery while turning and a small change in approach would favour keeping the fingers open.

```python
def lever_force_batch(O,A_or_None,e,ts,obs_override=None):
    u,tt,n=lever_vecs(O,e); out=[]
    obs=O[e,ts].copy()
    if obs_override is not None: obs=obs_override(obs)
    a=act(obs)
    for i,t in enumerate(ts):
        v=Jac(O[e,t,14:21])@(0.05*a[i,:7])*1000; out.append([v@u[t],v@tt[t],v@n[t]])
    return np.array(out), a
def widen(obs, w=0.0344):
    o=obs.copy(); o[:,60]=w; o[:,61]=-w; o[:,62:64]=0; return o
for name,O in [('tr',O_tr),('tg',O_tg)]:
    ph=phases(O); F0=[];F1=[];DA_app=[];A0app=[]
    for e in range(20):
        ts=np.where((ph[e]==1)&(np.arange(500)>first[e]))[0]
        if len(ts):
            f0,_=lever_force_batch(O,None,e,ts); f1,_=lever_force_batch(O,None,e,ts,widen); F0.append(f0);F1.append(f1)
        ta=np.where((ph[e]==0)&(np.arange(500)<first[e]))[0]
        if len(ta):
            a0=act(O[e,ta]); a1=act(widen(O[e,ta])); DA_app.append(np.abs(a1-a0)[:,:7].mean(0)); A0app.append(np.abs(a0)[:,:7].mean(0))
    F0=np.concatenate(F0);F1=np.concatenate(F1)
    print(name,'turning: forces rad/tang/ax orig',F0.mean(0).round(1),' with wide fingers',F1.mean(0).round(1))
    print(name,'approach (pre-contact): mean|a| ',np.mean(A0app,0).round(2),' mean|da| when fingers wide',np.mean(DA_app,0).round(2))
```
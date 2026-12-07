HYPOTHESIS: In the target environment robot0's gripper opens and closes about 0.53x as fast as in training (robot1 is unchanged). Because of this, robot0's fingers are still closing (gap 0.03-0.05 m) when the policy's mostly state-driven lift and inward pull begins. The grip then slips off or is loaded off-centre, and the pot tilts, drops or is released.

Run 40 showed that in training the policy usually reaches its pre-grasp pose (d0 ≈ 0.02-0.03 m) several steps (4-20) before it commands close. So closing robot0's gripper about 5-6 steps earlier should usually still happen with the grip site at the handle, not in mid-air. That supports the anticipation fix F1 (a bias on a7), which compensates for the slower gripper by starting the close earlier. I will now quantify both candidate fixes open-loop on all recorded observations, in both environments:
- F1, the b2[7] bias: close-onset lead, premature closes while still far from the handle (d0 > 0.06), and open commands during holding.
- F2, scaling robot0's finger-velocity inputs: how it changes the arm drive during the closing window.

F1 is supported if a bias of about 0.5 gives a 5-6 step lead with almost no closes at d0 > 0.06 and fewer hold-phase opens. It is refuted if the lead requires closing far from the handle.

```python
import numpy as np, pandas as pd
tr = np.load('/data/train_rollouts.npz', allow_pickle=True); tg = np.load('/data/target_rollouts.npz', allow_pickle=True)
W_orig = {k: load_original(k).copy() for k in NAMES}
def pre_out(W, obs):
    o = obs.reshape(-1,119); x,p0,h0,p1,h1,out = policy_forward(W, o)
    h1 = np.asarray(h1); return (h1 @ W['W2'].T + W['b2']).reshape(obs.shape[:-1]+(16,))
def d0of(obs): return np.linalg.norm(obs[...,13:16],axis=-1)
def onset(a7, d0):
    # first step with a7>0 for 3 consecutive steps while within 6 cm of handle
    E,T = a7.shape; res = np.full(E,-1)
    for e in range(E):
        pos = a7[e]>0
        for t in range(T-2):
            if pos[t] and pos[t+1] and pos[t+2] and d0[e,t]<0.06: res[e]=t; break
    return res
def summarize(W, ds, name):
    obs = ds['obs']; pa = pre_out(W, obs); a7 = pa[...,7]; d0 = d0of(obs)
    ph = ds['phases']; hold = ph[...,2] & ph[...,4]   # grasp0 & lift
    far = d0>0.06
    return dict(name=name, onset=onset(a7,d0), prem=np.mean(a7[far]>0), hold_open=np.mean(a7[hold]<0), pa=pa)
base_tr = summarize(W_orig, tr, 'orig'); base_tg = summarize(W_orig, tg, 'orig')
print('recorded-action check (max |clip(pre)-actions|):', np.abs(np.clip(base_tg['pa'],-1,1)-tg['actions']).max())
rows=[]
for dlt in [0.0,0.25,0.5,0.75,1.0]:
    W = {k:v.copy() for k,v in W_orig.items()}; W['b2'][7]+=dlt
    s_tr = summarize(W,tr,'tr'); s_tg = summarize(W,tg,'tg')
    lead_tr = base_tr['onset']-s_tr['onset']; lead_tg = base_tg['onset']-s_tg['onset']
    ok_tr = (base_tr['onset']>=0)&(s_tr['onset']>=0); ok_tg=(base_tg['onset']>=0)&(s_tg['onset']>=0)
    rows.append(dict(delta=dlt, lead_tr_med=np.median(lead_tr[ok_tr]), lead_tr_p10=np.percentile(lead_tr[ok_tr],10), lead_tr_p90=np.percentile(lead_tr[ok_tr],90),
                     lead_tg_med=np.median(lead_tg[ok_tg]), prem_tr=s_tr['prem'], prem_tg=s_tg['prem'], holdopen_tr=s_tr['hold_open'], holdopen_tg=s_tg['hold_open']))
print(pd.DataFrame(rows).round(4).to_string())
# distance to handle at the (new) onset step for delta=0.5, train episodes
W = {k:v.copy() for k,v in W_orig.items()}; W['b2'][7]+=0.5; s=summarize(W,tr,'tr'); d0tr=d0of(tr['obs'])
on0=base_tr['onset']; on5=s['onset']; m=(on0>=0)&(on5>=0)
print('d0 at onset orig  (p10,50,90):', np.percentile(d0tr[np.where(m)[0],on0[m]],[10,50,90]).round(3))
print('d0 at onset +0.5 (p10,50,90):', np.percentile(d0tr[np.where(m)[0],on5[m]],[10,50,90]).round(3))
```
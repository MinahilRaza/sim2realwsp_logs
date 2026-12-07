HYPOTHESIS: The target gripper's finger force limit is much lower, which makes the fingers open unevenly: finger 0, the one that meets the handle, stalls while finger 1 opens freely; the policy judges the gripper's opening almost entirely from finger 1, concludes it is open, and drives the arm forward, jamming finger 0 against the handle; in the pull phase the same weak gripper leaves finger 1 fully closed and finger 0 forced open, the policy reads "closed" and pulls 20-30% less than in training.

The pull-phase comparison shows the second effect quantitatively. In matched episodes the commanded pull rate in the target hold is 58-70 mrad/step against 71-84 in training, with finger 0 pinned at 0.040 and finger 1 at 0.000, and in episode 1 the door then sags from 0.302 to 0.271; reading finger 0 instead would raise the target command to 135-160. For the first effect, however, reading finger 0 alone is not enough: at the stall positions observed (finger 0 at 0.020-0.034) the policy's own gating still commands a clear advance, because it was trained to start advancing at about 0.014 m opening and let the strong finger force its way. What the situation needs is for the arm to hold back while finger 0 lags finger 1. I will test that idea as a counterfactual on recorded states before building anything: reduce the finger 1 opening the policy sees by an amount that grows with the lag of finger 0 behind finger 1 (zero for lags under about 2 mm, as in all training data), and measure the commanded advance and a[7] in the stuck states of target episodes 5, 14, 7, 9 and training episodes 9, 11, and the change on all other states.

```python
def lag_gate(S, centre=0.005, width=0.0025):
    lag = -(S[:,60]+S[:,61])                 # >0 when finger0 is less open than finger1
    return 0.5*(1+np.tanh((lag-centre)/width)), lag
def lagcorr_obs(S, c=0.03, centre=0.005, width=0.0025):
    g,_ = lag_gate(S, centre, width)
    S2 = S.copy(); S2[:,61] = np.minimum(S[:,61] + c*g, 0.0)   # finger1 read as less open (capped at closed)
    return S2
def report_states(name, S):
    b = a_out(W,S); g,lag = lag_gate(S)
    line = f'{name:28s} n={len(S):4d} f0 {S[:,60].mean():.3f} f1 {S[:,61].mean():+.3f} lag {1000*lag.mean():+5.1f}mm gate {g.mean():.2f} | base adv {1000*adv_rate(b).mean():+6.1f} a7 {b[:,7].mean():+.2f}'
    for c in [0.015,0.03]:
        o = a_out(W, lagcorr_obs(S,c)); line += f' | c={c}: adv {1000*adv_rate(o).mean():+6.1f} a7 {o[:,7].mean():+.2f}'
    o = a_out(W, reroute_obs(S,1.0)); line += f' | reroute: adv {1000*adv_rate(o).mean():+6.1f}'
    print(line)
report_states('target ep5 t44-60', Go[5,44:61]); report_states('target ep5 t60-150', Go[5,60:150])
report_states('target ep14 t48-60', Go[14,48:61]); report_states('target ep14 t60-125', Go[14,60:125])
report_states('target ep7 t34-60', Go[7,34:61]); report_states('target ep7 t60-100', Go[7,60:100])
report_states('target ep9 t30-60', Go[9,30:61]); report_states('target ep9 t60-290', Go[9,60:290])
report_states('train ep9 t30-60', To[9,30:61]); report_states('train ep9 t60-120', To[9,60:120])
report_states('train ep11 t35-60', To[11,35:61]); report_states('train ep11 t60-115', To[11,60:115])
report_states('train ep5 t44-58 (ok)', To[5,44:59]); report_states('train ep14 t48-60 (ok)', To[14,48:61])
# effect on all training states: how often is the gate on and how much do actions change
for name,O in [('train',To),('target',Go)]:
    S = O.reshape(-1,64); g,lag = lag_gate(S)
    b = np.clip(a_out(W,S),-1,1); o = np.clip(a_out(W,lagcorr_obs(S,0.03)),-1,1)
    dch = np.abs(o-b).max(1)
    print(f'{name}: gate>0.1 in {100*(g>0.1).mean():.2f}% of steps, gate>0.5 in {100*(g>0.5).mean():.2f}%; max|d action|>0.1 in {100*(dch>0.1).mean():.2f}% of steps; episodes with any gate>0.5: {int(((g.reshape(O.shape[0],500)>0.5).any(1)).sum())}/{O.shape[0]}')
```
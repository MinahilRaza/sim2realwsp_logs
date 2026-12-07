HYPOTHESIS: In the target environment robot0's gripper opens and closes about 0.53x as fast as in training, while both arms keep the training timing of their lift (robot1's own gripper is normal). Robot0 therefore loses synchrony and is still closing when the lift begins, so the grasp slips or is off-centre.

Run 72 confirms the hover risk is real. When robot0's fingers close early during a hover, the policy does not finish its descent; it slows down. The vertical drive changes from -1.0 to -0.6 mm/step in training hover windows and from -1.1 to -0.7 in target seeds 1, 5 and 6, and the toward-handle drive falls by about 30-40%. An early close during a hover would therefore close about 2 cm above the bar, and with retries rarely succeeding (1 of 5 in the target), these episodes are at risk under F1g (0.55).

The amplitude must stay below the level that flips the policy's plateau during hover, while still giving useful lead on normal ramps. I will compare the original a7 pre-activation in hover windows with the normal ramp at each step before onset. That shows how much offset a hover tolerates (p7 + offset staying negative) and what lead each amplitude buys in normal episodes. I will also tabulate the full set of proxies (lead, closed by lift, early/late, hover-episode contact height) for amplitudes from 0.2 to 0.55.

If hover p7 typically sits at or below -0.4 while normal ramps cross -0.4 about 5 steps before onset, an amplitude of about 0.35-0.4 is the best compromise.

```python
p7o=base_tr['pa'][...,7]
hv=[];nr={k:[] for k in range(1,13)}
for e in np.where(hov_ep)[0]:
    o_=base_tr['onset'][e]; hv.append(p7o[e,on_g[e]:o_-3])
for e in np.where(nrm_ep)[0]:
    o_=base_tr['onset'][e]
    for k in range(1,13):
        if o_-k>=0: nr[k].append(p7o[e,o_-k])
hv=np.concatenate(hv)
print('HOVER windows orig a7 pre-act: p10/25/50/75/90', np.percentile(hv,[10,25,50,75,90]).round(2), ' frac > -0.2/-0.3/-0.4/-0.5:', [np.mean(hv>t).round(2) for t in [-0.2,-0.3,-0.4,-0.5]])
print('NORMAL eps a7 pre-act at k steps before onset (median, p75):', {k:(round(float(np.median(v)),2), round(float(np.percentile(v,75)),2)) for k,v in nr.items()})
# hover-episode contact height (dz at modelled contact) and per-class leads for a range of gate amplitudes
rows=[]
for amp in [0.2,0.3,0.35,0.4,0.45,0.55]:
    W,_=gated_edit2([202,31],[1,1],amp=amp); r=evaluate(W,f'F1g {amp}')
    gs=sim_gripper(W,obs_tr,0.111,0.263)[0]; tc=first_below(gs,0.025,5)
    dzh=[obs_tr[e,tc[e],15] for e in np.where(hov_ep)[0] if tc[e]>=0]; dzn=[obs_tr[e,tc[e],15] for e in np.where(nrm_ep)[0] if tc[e]>=0]
    r['hover_dz_med']=np.median(dzh); r['hover_frac_dz<-.012']=np.mean(np.array(dzh)<-0.012); r['normal_frac_dz<-.012']=np.mean(np.array(dzn)<-0.012)
    rows.append(r)
print(pd.DataFrame(rows).drop(columns=['retry_tg','hold_open_tr']).round(3).to_string())
```
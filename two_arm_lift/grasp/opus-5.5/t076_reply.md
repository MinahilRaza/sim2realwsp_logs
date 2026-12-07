HYPOTHESIS: In the target environment robot0's gripper opens and closes about 0.53x as fast as in training, while both arms keep the training timing of their lift (robot1's own gripper is normal). Robot0 therefore loses synchrony and is still closing when the lift begins, so the grasp slips or is off-centre.

Run 74's per-seed view of the recorded target episodes narrows the amplitude to 0.35-0.4.
- **Hover successes seeds 1 and 6.** Their modelled contact stays near grasp height up to amplitude 0.35 (dz -0.004 / -0.005) and is borderline at 0.4 (-0.006 / -0.011). At 0.45 and above they would close 1.4-2.1 cm above the handle.
- **Steep-ramp failures.** At 0.4, seed 72 closes 4 steps before lift (originally +2 after), 65 exactly at lift start (originally +4), and 79 and 56 one step after (originally +4).
- **Seed 73.** It stays at dz -0.013 at every amplitude, so its failure has another cause.

The single-gate amplitude is therefore capped by hover safety below the physically ideal 0.5-0.6.

I will test whether a second gate term can recover more lead on normal ramps without touching hover. The second term is a hover-suppressing approach unit (17 or 241), each calibrated to 0 while holding. I compare these combinations with F1g at 0.35 and 0.4 on:
- late and early contacts;
- the share of hover and normal episodes contacting more than 1.2 cm above the handle;
- retry and hold-phase opens;
- the key target seeds.

A combination is worth adopting only if it lowers late contacts below F1g 0.4's 12% while keeping the hover-high share at about 14% or below and seeds 1/6 above -0.012.

```python
def two_term(a, unit, b):
    W={k:v.copy() for k,v in W_orig.items()}
    if a>0:
        Wa,_=gated_edit2([202,31],[1,1],amp=a); W['W2'][7]+=Wa['W2'][7]-W_orig['W2'][7]; W['b2'][7]+=Wa['b2'][7]-W_orig['b2'][7]
    if b>0:
        z=H[:,unit]; m_a=np.median(z[appr2_all]); m_c=np.median(z[hold_all]); k=b/(m_a-m_c)
        W['W2'][7,unit]+=k; W['b2'][7]+=-k*m_c
    return W
def full_eval(W,label):
    r=evaluate(W,label); gs=sim_gripper(W,obs_tr,0.111,0.263)[0]; tc=first_below(gs,0.025,5)
    dzh=np.array([obs_tr[e,tc[e],15] for e in np.where(hov_ep)[0] if tc[e]>=0]); dzn=np.array([obs_tr[e,tc[e],15] for e in np.where(nrm_ep)[0] if tc[e]>=0])
    r['hov_hi']=np.mean(dzh<-0.012); r['nrm_hi']=np.mean(dzn<-0.012)
    gt=sim_gripper(W,obs_tg,0.111,0.263)[0]; t30=first_below(gt,0.03,5); t25=first_below(gt,0.025,5)
    for s in [1,6]: i=int(np.where(seeds_tg==s)[0][0]); r[f'dz_s{s}']=obs_tg[i,t25[i],15]
    for s in [65,79,56]: i=int(np.where(seeds_tg==s)[0][0]); r[f'tl_s{s}']=t30[i]-ls_tg[i]
    return r
rows=[full_eval(gated_edit2([202,31],[1,1],amp=0.35)[0],'F1g 0.35'), full_eval(gated_edit2([202,31],[1,1],amp=0.4)[0],'F1g 0.4')]
for a,u,b in [(0.3,17,0.2),(0.3,17,0.3),(0.35,17,0.2),(0.3,241,0.2),(0.3,241,0.3),(0.35,241,0.2),(0.25,241,0.35)]:
    rows.append(full_eval(two_term(a,u,b),f'F1g {a} + u{u} {b}'))
print(pd.DataFrame(rows).drop(columns=['lead_hover_med','lead_norm_p25','closed_lift_tgT']).round(3).to_string())
```
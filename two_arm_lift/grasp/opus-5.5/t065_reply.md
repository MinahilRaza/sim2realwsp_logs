HYPOTHESIS: In the target environment robot0's gripper opens and closes about 0.53x as fast as in training, while both arms keep the training timing of their lift (robot1's own gripper is normal). Robot0 therefore loses synchrony and is still closing when the lift begins, so the grasp slips or is off-centre.

Run 63 found a unit that already encodes "about to grasp". Unit 17 is high (+0.56) only while robot0 is actively approaching the handle. It is low and nearly equal while holding (-0.93) and when closed on nothing (-0.82), negative while hovering (-0.75), and in between in the far approach (+0.02). It acts like the AND of "fingers open" and "actively approaching" that the anticipation needs. Unit 175 shows a similar but weaker pattern.

Gating the a7 offset with unit 17 should suppress the premature closes during hover (offset about 0.07 instead of 0.5). It also allows a somewhat larger offset during active approach, giving more lead in the steep-ramp episodes where F1g gave only 2-4 steps.

I will calibrate with two medians. The offset is 0 at the median activation while holding, and equals the target amplitude at the median activation in "actively descending near the handle" states (pre-onset, d0 < 0.06, grip-site descent faster than 2 mm/step, a physical definition). I will test amplitudes of 0.5-0.8 for units 17 and 17+175, using the same offline checks as before plus the hover/normal split.

The gate is better than F1g if hover leads drop to a few steps, normal leads stay at 5-8 steps, late contacts stay at 4% or below with fewer early ones, and retries and holding are unchanged.

```python
appr2=pre_tr_m&(d0of(obs_tr)<0.06)&(vz<-2.0)
appr2_all=np.r_[appr2.reshape(-1), np.zeros(20*500,bool)]
def unit_gate_edit(units, amp):
    W={k:v.copy() for k,v in W_orig.items()}
    z=np.mean([H[:,j] for j in units],axis=0); m_a=np.median(z[appr2_all]); m_c=np.median(z[hold_all]); k=amp/(m_a-m_c)
    for j in units: W['W2'][7,j]+=k/len(units)
    W['b2'][7]+=-k*m_c
    return W,(m_a,m_c,k)
hov_ep=okl&(lead>10); nrm_ep=okl&(lead<=10)   # episode classes from F1g analysis (hover vs normal)
def evaluate(W, label):
    ptr=pre_out(W,obs_tr); ptg=pre_out(W,obs_tg)
    on_n=onset(ptr[...,7],d0of(obs_tr)); ld=base_tr['onset']-on_n; v=(on_n>=0)&(base_tr['onset']>=0)
    gs=sim_gripper(W,obs_tr,0.111,0.263)[0]; a=gap_at(gs,ls_tr); el=early_late(gs,obs_tr,tm_tr,ezmin_tr)
    tcb=t_closed_sim(W,obs_tg,0.111,0.263); b=gap_at(sim_gripper(W,obs_tg,0.111,0.263)[0],ls_tg)
    con_tg=(~pre_tg_m)&(gap(obs_tg)<0.01)&(~ph_tg[...,2])
    return dict(edit=label, lead_hover_med=np.median(ld[v&hov_ep]), lead_norm_p25=np.percentile(ld[v&nrm_ep],25), lead_norm_med=np.median(ld[v&nrm_ep]),
                closed_lift_trT=np.nanmean(a<0.03), closed_lift_tgT=np.nanmean(b<0.03), early=el[0], late=el[1], good=el[2],
                retry_tg=np.mean(ptg[...,7][con_tg]<0), hold_open_tr=np.mean(ptr[...,7][holdm]<0),
                tg_lag_vs_twin=np.median((tcb-tcr)[(tcb>=0)&(tcr>=0)]))
rows=[evaluate(W_orig,'orig'),evaluate(Wg2,'F1g (u202+31, 0.5)')]
for units in [[17],[17,175]]:
    for amp in [0.5,0.6,0.7,0.8]:
        W,p=unit_gate_edit(units,amp); rows.append(evaluate(W,f'G{"+".join(map(str,units))} amp {amp}'))
print('calib G17:', np.round(unit_gate_edit([17],0.6)[1],3))
print(pd.DataFrame(rows).round(3).to_string())
```
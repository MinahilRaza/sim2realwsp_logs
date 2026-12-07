HYPOTHESIS: In the target the handle is harder to turn, and the policy then reads two shifted cues during the turn: the finger positions (0.015-0.019 in the target vs 0.034-0.036 in training) and the eef-to-handle distance (4.2 cm vs 2.0 cm). It interprets both as "not engaged yet" and pushes far too weakly (a3 0.03 vs 0.7, a5 0.05 vs 0.54).

The bin table shows that in the 0.3-0.9 rad handle window the target arm actions are weaker across joints 0-5, not reversed. The gripper command is also about +0.14 instead of about -0.02, and the fingers read 0.015-0.019 instead of 0.034-0.036. Earlier notes said that substituting the gripper observations or the handle-to-eef vector restores some joints. Now I'll quantify, per joint and per handle bin, how much of the weak push comes from each input group (finger readings, handle-to-eef, joint velocity/acceleration) by counterfactual forward passes on target observations. I'll replace each group by a training-bin constant, which is the kind of change a W0/b0 edit can make. The same substitutions will be run on training observations to see what each one would cost there. Whichever group restores the target actions toward the training means without disturbing the training actions is the cause I should edit.

```python
import numpy as np, pandas as pd
Wcur = current_weights()
def acts(Obs):
    o = Obs.reshape(-1, 64)
    return np.clip(policy_forward(Wcur, o)[-1], -1, 1).reshape(Obs.shape[:-1] + (8,))
a_tg0 = acts(O_tg); a_tr0 = acts(O_tr)
hqa_tg = np.abs(O_tg[...,13]); hqa_tr = np.abs(O_tr[...,13])
m_tg = (hqa_tg>0.3)&(hqa_tg<0.9)&(O_tg[...,6]<0.02)
m_tr = (hqa_tr>0.3)&(hqa_tr<0.9)&(O_tr[...,6]<0.02)
print('contact steps TG', m_tg.sum(), 'TR', m_tr.sum())
groups = {
 'grip_qpos': list(range(60,62)), 'grip_qvel': [62,63], 'grip_all': list(range(60,64)),
 'h2e': [10,11,12], 'd2e': [7,8,9], 'h2e+d2e': [7,8,9,10,11,12],
 'jvel': list(range(35,42)), 'jacc': list(range(42,49)),
 'jvel+jacc': list(range(35,49)),
 'eef_pos': [49,50,51],
}
ref = a_tr0[m_tr][:,:7].mean(0)
print('TR mean contact a (0-6):', ref.round(2))
print('TG orig mean contact a   :', a_tg0[m_tg][:,:7].mean(0).round(2), ' L1 to TR', np.abs(a_tg0[m_tg][:,:7].mean(0)-ref).sum().round(2))
rows=[]
for gname, cols in groups.items():
    for src_name, src in [('TRcontact', O_tr[m_tr].mean(0))]:
        Om = O_tg.copy(); Om[..., cols] = src[cols]
        a_m = acts(Om)
        am = a_m[m_tg][:,:7].mean(0)
        Omr = O_tr.copy(); Omr[..., cols] = src[cols]
        a_r = acts(Omr)
        dtr_contact = np.abs(a_r[m_tr][:,:7]-a_tr0[m_tr][:,:7]).mean()
        dtr_all = np.abs(a_r[...,:7]-a_tr0[...,:7]).mean()
        rows.append(dict(group=gname, L1_TG_to_TRmean=np.abs(am-ref).sum(), grip_cmd=a_m[m_tg][:,7].mean(),
                         **{f'a{j}':am[j] for j in range(7)}, dTR_contact=dtr_contact, dTR_all=dtr_all))
df_cf = pd.DataFrame(rows).round(3)
pd.set_option('display.width',250); pd.set_option('display.max_columns',30)
print(df_cf.to_string())
```
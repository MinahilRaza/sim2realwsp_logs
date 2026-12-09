HYPOTHESIS: The target pipeline also limits the arm. When commanded fully down (rel +0.6), the shoulder pitch sh1 reaches only rel ≈ +0.42 (max 0.46) instead of +0.54 (max 0.66) in training, so the forearm sits higher and at a different angle. Combined with the ±0.15 base velocity cap and the extra lag, this changes where and how the arm meets the box.

The joint-by-joint tracking comparison shows that sh0, el1 and wr0 follow their commands identically in both environments. el0 has the same command-independent clamp at about -0.63/-0.67 rel in both, which looks like an arm-control-stage limit common to both. sh1, however, is commanded to +0.6 (saturated) in 99% of steps in both environments, yet settles at 0.42 in the target versus 0.54 in training, even in free space before any contact (target 0, t = 0-4 s). So something in the target arm path stops sh1 about 0.12 rad short. I will trace sh1 through every stage of the target command path (act_arm → arm_target_abs → wrapper arm_ref → sdk_sent_arm → measured arm_q) at steps where the policy commands sh1 = +0.6. In training I will compare arm_target_rel → mid_out (arm part) → arm_q. If the shortfall appears at a specific stage (a clamp in arm_target_abs or sdk_sent_arm), it is a configured limit in the target controller; if the reference reaches the target but the joint does not, it is the real arm (torque or gravity).

```python
c=C[0]; p=P[0]
cols=['act_arm[1]']; 
sel=np.where(np.clip(p['raw[4]'].values,-1,1)>0.99)[0]
sel=sel[(sel>50)&(sel<600)][::40]
df=pd.DataFrame({'step':sel,'raw4':p['raw[4]'].values[sel].round(2),'act_arm1':p['act_arm[1]'].values[sel].round(3),'arm_target_abs1':c['arm_target_abs[1]'].values[sel].round(3),
   'arm_ref1':c['wrapper_out.arm_ref[1]'].values[sel].round(3),'sdk_arm1':c['sdk_sent_arm[1]'].values[sel].round(3),'arm_q1':c['arm_q[1]'].values[sel].round(3),
   'act_arm2':p['act_arm[2]'].values[sel].round(3),'tgt2':c['arm_target_abs[2]'].values[sel].round(3),'ref2':c['wrapper_out.arm_ref[2]'].values[sel].round(3),'sdk2':c['sdk_sent_arm[2]'].values[sel].round(3),'q2':c['arm_q[2]'].values[sel].round(3)})
print(df.to_string())
# all target: when sh1 commanded saturated, stats per stage
st=[]
for p,c in zip(P,C):
    m=np.clip(p['raw[4]'].values,-1,1)>0.99
    st.append(np.c_[p['act_arm[1]'].values[m], c['arm_target_abs[1]'].values[m], c['wrapper_out.arm_ref[1]'].values[m], c['sdk_sent_arm[1]'].values[m], c['arm_q[1]'].values[m]])
st=np.concatenate(st); print('target sh1 stages (act, target_abs, arm_ref, sdk, q) median:', np.nanmedian(st,0).round(3))
# training: mid_out components when sh1 saturated
m=np.clip(Atr[:,4],-1,1)>0.99
MO=flat(tr,'mid_out',100); ATR=flat(tr,'arm_target_rel',100); AQ=flat(tr,'arm_q',100)
print('train: arm_target_rel[1] median', np.median(ATR[m,1]).round(3), ' arm_q[1] median', np.median(AQ[m,1]).round(3), ' mid_out medians', np.median(MO[m],0).round(3))
mo_t=np.concatenate([arr(c,'low.policy.s.out.action',12)[np.clip(p['raw[4]'].values,-1,1)>0.99] for p,c in zip(P,C)])
print('target: low out medians', np.median(mo_t,0).round(3))
```
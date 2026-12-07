HYPOTHESIS: the policy's relay-like feedback on the velocities/accelerations of the redundant joints 0/2/4/5/6 produces slow large limit cycles in the half-gain target plant that contaminate a[7] and the wrist pose; the slower descent velocity of joints 1/3 additionally mimics the pre-grasp slowdown.

Zeroing all acceleration inputs weakens the decisive close in training (prestop a[7] 0.54→0.21, close-phase 0.82→0.43), so the policy evidently uses the deceleration of the descent joints 1/3 as a legitimate "arrived" cue; I should therefore restrict the acceleration edit to the redundant joints (whose accelerations only carry the dither) and keep acc 1/3 (possibly rescaled like the velocities, since the target accelerations are ~0.5×). I now evaluate the variant A + A2 + acc zero on joints {0,2,4,5,6} (with and without scaling acc1/acc3 by 1/0.5) on all phases in both environments, looking for: hold-phase open votes ≈0, redundant-joint saturation ≈0, premature close fractions at training level, and prestop/close a[7] close to the original.

```python
def apply_variant2(O, vz=(0,2,4,5,6), s13=1.39, acc_zero=(0,2,4,5,6), sacc13=1.0):
    Oc=O.copy()
    Oc[:,[31+j for j in vz]]=0
    Oc[:,[32,34]]*=s13
    Oc[:,[38+j for j in acc_zero]]=0
    Oc[:,[39,41]]*=sacc13
    return Oc
V={'orig':dict(vz=(),s13=1,acc_zero=()), 'A+A2+A3':dict(acc_zero=tuple(range(7))), 'A+A2+accR0':dict(), 'A+A2+accR0+acc13x2':dict(sacc13=2.0), 'A+accR0':dict(s13=1.0)}
for env,P,Sd,Sh in [('TRAIN',Ptr,S_tr_d,S_tr_h),('TARGET',Ptg,S_tg_d,S_tg_h)]:
    print(env)
    idx=np.digitize(Sd[:,9],bins)
    for name,kw in V.items():
        ad=policy_act(W,apply_variant2(Sd,**kw)); ah=policy_act(W,apply_variant2(Sh,**kw))
        pf=[(ad[idx==k,7]>0).mean().round(2) for k in range(1,len(bins))][2:]
        line='  %-20s descent posfrac(-0.04..0.01) %s | hold open %.3f satR %.2f |'%(name,pf,(ah[:,7]<0).mean(),(np.abs(ah[:,[0,2,4,5,6]])>0.9).mean())
        for ph in ['prestop','close','lift']:
            a=policy_act(W,apply_variant2(P[ph],**kw)); line+=' %s a7 %.2f(%.2f) a1 %.2f'%(ph,a[:,7].mean(),(a[:,7]>0).mean(),a[:,1].mean())
        print(line)
```
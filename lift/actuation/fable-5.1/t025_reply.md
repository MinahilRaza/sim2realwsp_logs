HYPOTHESIS: the policy's saturated velocity (and possibly acceleration) feedback on the redundant joints turns into slow limit cycles in the half-gain target plant and contaminates a[7]; in addition the policy reads the slower target descent velocity of joints 1/3 (0.11 vs 0.16 rad/s) as the pre-grasp slowdown, which also pushes a[7] positive too early.

With edit A the residual premature close votes are explained by the joints-1/3 descent velocity (swap → a[7] 0.28→0.17), by eef orientation differences produced by the wrist oscillation, and by gripper_qvel (fingers already moving from earlier votes — self-reinforcing). Two further ingredients are therefore worth testing: (A2) rescale the perceived velocity of the descent joints 1/3 by 1/0.72 so the target plateau descent looks like the training plateau (velocity-anticipation fix), and (A3) attenuate the joint_acc inputs, since joint_acc drives the still-saturated wrist commands a[4]/a[6] in the target hold and its statistics changed (std 0.45×). I now evaluate variants A, A+A2, A+A3, A+A2+A3 on descent and hold states in both environments: a[7] positive fractions by height bin, hold-phase open votes, saturation of the redundant joints, and changes in a[1]/a[3]. Confirmation: the target's premature positive fraction in the −0.04…−0.02 bins should drop toward the training values without changing the descent commands.

```python
def apply_variant(O, vz=(0,2,4,5,6), s13=1.0, sacc=1.0, acc_js=range(7)):
    Oc=O.copy()
    Oc[:,[31+j for j in vz]]=0
    Oc[:,[32,34]]*=s13
    Oc[:,[38+j for j in acc_js]]*=sacc
    return Oc
variants2={'orig':dict(vz=(),s13=1,sacc=1), 'A':dict(), 'A+A2(1.39)':dict(s13=1.39), 'A+A3(acc=0)':dict(sacc=0.0), 'A+A2+A3':dict(s13=1.39,sacc=0.0), 'A+A2+acc0.5':dict(s13=1.39,sacc=0.5)}
bins=np.arange(-0.06,0.011,0.01)
for lab,O in [('TRAIN descent',S_tr_d),('TARGET descent',S_tg_d)]:
    print(lab); idx=np.digitize(O[:,9],bins); a_or=policy_act(W,O)
    for name,kw in variants2.items():
        a=policy_act(W,apply_variant(O,**kw))
        pf=[(a[idx==k,7]>0).mean().round(2) for k in range(1,len(bins))]
        print('  %-14s posfrac %s | mean|da1|,|da3| %.3f %.3f | sat a2,a4,a6 %.2f %.2f %.2f'%(name,pf,np.abs(a[:,1]-a_or[:,1]).mean(),np.abs(a[:,3]-a_or[:,3]).mean(),*(np.abs(a[:,[2,4,6]])>0.9).mean(0)))
for lab,O in [('TRAIN hold',S_tr_h),('TARGET hold',S_tg_h)]:
    print(lab); a_or=policy_act(W,O)
    for name,kw in variants2.items():
        a=policy_act(W,apply_variant(O,**kw))
        print('  %-14s a7 mean %.2f open-votes %.3f | sat a0,a2,a4,a5,a6 %s | mean|a1|,|a3| %.2f %.2f'%(name,a[:,7].mean(),(a[:,7]<0).mean(),(np.abs(a[:,[0,2,4,5,6]])>0.9).mean(0).round(2),np.abs(a[:,1]).mean(),np.abs(a[:,3]).mean()))
```
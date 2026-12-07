HYPOTHESIS: the policy runs a bang-bang velocity-damping dither on joints 0/2/4/5/6 (a[2] = −sign(v2)) that is a period-2 oscillation in the training plant but a slow period-8–10 oscillation in the half-gain target plant; because a[7] is contaminated by these dither velocities (∂a7/∂v2 ≈ −5 per rad/s), the sign-integrating gripper receives several consecutive close votes during the negative-v2 half-cycles and starts closing 1–2 cm too high, after which the finger motion makes the policy stop the arm and complete the grasp at the wrong height.

The step-by-step course shows exactly this: in training a[2] flips sign every step and a[7] alternates (+0.0…+0.5 / −0.5…−0.9), so the gripper target does not drift; in the target the a[2] cycle lasts ~10 steps and a[7] is positive for 2+ consecutive steps at g2c_z≈−0.02 (fingers 0.039→0.036), and 7 consecutive steps later. I will now quantify counterfactually, on all descent states (fingers open) in both environments and on hold-phase states, how a[7] and the arm actions change when the dither-joint velocities (0,2,4,5,6) are zeroed or scaled, versus scaling all velocities. The hoped-for result: a[7] stays negative during the descent above the training close height, becomes positive at the normal height, and remains positive in the hold phase, with arm actions for joints 1 and 3 essentially unchanged.

```python
def states(d, eps, phase):
    out=[]
    for i in eps:
        o=d['obs'][i]; a=d['actions'][i]
        for t in range(40,500):
            if phase=='descent' and o[t,56]>0.035 and t<300: out.append(o[t])
            if phase=='hold' and d['is_success'][i,t] and t>200: out.append(o[t])
    return np.array(out)
S_tr_d=states(tr,range(100),'descent'); S_tg_d=states(tg,range(20),'descent')
S_tr_h=states(tr,range(100),'hold'); S_tg_h=states(tg,range(20),'hold')
print('n states', len(S_tr_d), len(S_tg_d), len(S_tr_h), len(S_tg_h))
def variants(O):
    v={}
    v['orig']=O
    for name,js in [('zero dither v0,2,4,5,6',[0,2,4,5,6]),('zero v2',[2]),('zero v2,6',[2,6]),('zero all v',list(range(7)))]:
        Oc=O.copy(); Oc[:,[31+j for j in js]]=0; v[name]=Oc
    for s in [0.5,0.25]:
        Oc=O.copy(); Oc[:,31:38]*=s; v['scale all v %.2f'%s]=Oc
    return v
bins=np.arange(-0.06,0.011,0.01)
for lab,O in [('TRAIN descent',S_tr_d),('TARGET descent',S_tg_d)]:
    print(lab)
    idx=np.digitize(O[:,9],bins)
    for name,Oc in variants(O).items():
        a=policy_act(W,Oc)
        pf=[(a[idx==k,7]>0).mean().round(2) for k in range(1,len(bins))]
        print('  %-26s pos-frac by g2cz bin %s | mean|da1|,|da3| %.2f %.2f'%(name, pf, np.abs(a[:,1]-policy_act(W,O)[:,1]).mean(), np.abs(a[:,3]-policy_act(W,O)[:,3]).mean()))
for lab,O in [('TRAIN hold',S_tr_h),('TARGET hold',S_tg_h)]:
    print(lab)
    for name,Oc in variants(O).items():
        a=policy_act(W,Oc)
        print('  %-26s a7 mean %.2f frac>0 %.3f | mean|da1| %.2f'%(name, a[:,7].mean(), (a[:,7]>0).mean(), np.abs(a[:,1]-policy_act(W,O)[:,1]).mean()))
```
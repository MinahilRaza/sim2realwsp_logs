HYPOTHESIS: the policy's relay-like feedback on joint velocities and accelerations of the redundant joints produces a harmless period-2 dither in the training plant but slow large limit cycles in the half-gain target plant, which contaminate a[7] (premature close votes in descent, open votes in hold) and perturb the wrist; additionally the slower descent velocity of joints 1/3 is read as the pre-grasp slowdown.

Open-loop, the combination A (zero velocity inputs of joints 0/2/4/5/6) + A3 (zero joint_acc inputs) + A2 (scale perceived v1/v3 by 1/0.72) brings the target's premature close-vote fractions down to the training values (−0.03…−0.02 bin: 0.30→0.16 vs train 0.15), eliminates hold-phase open votes (0.22→0.01) and removes almost all saturation of the redundant joints, while changing a[1]/a[3] descent commands by only ~0.01–0.03 on average. Before saving I must make sure the phases that depend on timing are not broken: the stop decision at the end of the descent, the lift (a[1]/a[3] negative after grasp), and the gripper command right after closing. I compare the actions under the variants on these phase-specific states in both environments; a good sign is small changes of a[1]/a[3] around the stop and during the lift and a[7] staying ≥ +0.5 in the lift/hold.

```python
def phase_states(d, n):
    P={'prestop':[], 'lift':[], 'close':[]}
    for i in range(n):
        o=d['obs'][i]; a=d['actions'][i]; ts=stop_time(d,i)
        tl=first_true(d['is_success'][i]); tc=next((t for t in range(40,499) if a[t,7]>0.5 and a[t+1,7]>0.5), -1)
        if ts>0: P['prestop']+= list(o[ts-4:ts+1])
        if tl>0: P['lift']+= list(o[max(tc,tl-25):tl+10])
        if tc>0: P['close']+= list(o[tc:tc+8])
    return {k:np.array(v) for k,v in P.items()}
Ptr=phase_states(tr,100); Ptg=phase_states(tg,20)
for env,P in [('TRAIN',Ptr),('TARGET',Ptg)]:
    for ph,O in P.items():
        a_or=policy_act(W,O)
        line='%s %-8s n=%4d | orig a1 %.2f a3 %.2f a7 %.2f(frac>0 %.2f)'%(env,ph,len(O),a_or[:,1].mean(),a_or[:,3].mean(),a_or[:,7].mean(),(a_or[:,7]>0).mean())
        for name in ['A','A+A2+A3','A+A2+acc0.5']:
            a=policy_act(W,apply_variant(O,**variants2[name]))
            line+=' | %s: a1 %.2f a3 %.2f a7 %.2f(%.2f) d1 %.2f'%(name,a[:,1].mean(),a[:,3].mean(),a[:,7].mean(),(a[:,7]>0).mean(),np.abs(a[:,1]-a_or[:,1]).mean())
        print(line)
```
HYPOTHESIS: Robot0's gripper is force-limited in the target environment (fingers about 1.8x slower). The policy gates robot0's lift on robot0's finger velocity, so the slower closing reads as "almost done": robot0 starts rising, its own joint-velocity momentum keeps it rising, and it leaves the handle before clamping.

With robot0's joint velocities frozen at the start of each closing window, the original policy still gives small positive lift intents during slow closing (seed 65: +0.19 to +0.82). Those seed the runaway rise seen in the recordings. Under A (finger-velocity inputs × 1.8), the same states give mostly negative intents during closing in seeds 65, 72, 79 and 56 (about -0.1 to -1.4). They turn positive only once the fingers stop on the handle (v ≈ 0), which is the training pattern. Seed 11, which also fails in training, stays positive. This is good evidence that A removes the trigger rather than just damping it. Seed 53 is a different symptom: robot0's gripper reopened (a7 = -0.71 at step 40) before its slow fingers had closed, as if it judged the closure stalled. If finger velocity is also the policy's "closure progressing" cue, A should prevent such aborts. So I will check robot0's gripper command during the closing windows of all target episodes:
- how often a7 turns negative (abort) while the fingers are still wide open and moving, under the original and under A;
- step-by-step detail for seed 53.

```python
def abort_stats(Wx, d, eps):
    n=0; neg=0
    for e in eps:
        O=d['obs'][e]; P=d['phases'][e]
        a=policy_act(Wx,O)
        for t in range(15,200):
            if O[t,67]< -0.005 and (O[t,65]-O[t,66])>0.03 and not P[t,2] and O[t,2]-0.8<0.09:
                n+=1; neg+= a[t,7]<0
    return n, neg, round(neg/max(n,1),3)
for nm,Wx in [('orig',Worig),('A',WA)]:
    print(nm,'target closing states n, a7<0, frac', abort_stats(Wx,tg,range(20)), ' train', abort_stats(Wx,tr,range(100)))
i53=13; O=tg['obs'][i53]
ao=policy_act(Worig,O); aA=policy_act(WA,O)
for t in range(22,46,2):
    print(f' t{t} gap0 {O[t,65]-O[t,66]:.3f} v0 {O[t,67]:+.3f} rel0 {O[t,13:16]} a7 rec {tg["actions"][i53,t,7]:+.2f} orig {ao[t,7]:+.2f} A {aA[t,7]:+.2f} | L0 o {lift_intent(ao[t])[0]:+.2f} A {lift_intent(aA[t])[0]:+.2f}')
```
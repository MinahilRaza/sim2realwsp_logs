HYPOTHESIS: Robot0's gripper is force-limited in the target environment, so its fingers move at a capped ~0.040 m/s instead of ~0.07 m/s. The policy holds robot0's arm back during closing by reading robot0's finger velocity, so the slower closing reads as "almost done" and the arm lifts before the grasp is made.

The precise speeds give a clean ratio. Robot0's free-space finger speed in the target is flat at 0.00183-0.0021 m/step against 0.0030-0.0039 in training: ratio 1.74 closing and 1.83 opening at the 75th percentile. Robot1 is unchanged (ratio 1.01-1.02), so it serves as a control. A flat cap in both directions is what a lower finger-actuator force limit produces, with velocity ≈ (force - friction)/damping. Candidate fix A is an input recalibration: scale W0 columns 67-68 (robot0 finger velocities) by k ≈ 1.8 and correct b0 so the result equals feeding the network k times the raw velocity. Then a target finger closing at the cap reads like a training finger closing at full speed. Below I build this in memory, without saving yet. The offline check: on target states where robot0 is closing but has not yet grasped, robot0's lift intent should fall to the training-closing level (about 0 mm/step). States where the fingers are still (holding, reaching) should not change.

```python
print('clip_obs', NORM['clip_obs'], 'eps', NORM['epsilon'])
s_all = np.sqrt(NORM['obs_var']+NORM['epsilon']); m_all = NORM['obs_mean']
def scale_inputs(Wd, cols, k):
    W2_=dict((n,Wd[n].copy()) for n in Wd)
    for c in cols:
        W2_['b0'] = W2_['b0'] + Wd['W0'][:,c]*(k-1)*m_all[c]/s_all[c]
        W2_['W0'][:,c] = Wd['W0'][:,c]*k
    return W2_
Worig = {n: load_original(n) for n in NAMES}
WA = scale_inputs(Worig, [67,68], 1.8)
# check equivalence: feeding scaled raw velocity to original == candidate on raw obs
o=tg['obs'][3,:100].copy(); o2=o.copy(); o2[:,67:69]*=1.8
print('equivalence max diff', np.abs(policy_act(Worig,o2)-policy_act(WA,o)).max())
# target states: robot0 closing (a7>0 recent, finger vel < -0.01) and not yet grasp0, pot not lifted
def select(d, eps, cond):
    S=[]
    for e in eps:
        O=d['obs'][e]; A=d['actions'][e]; P=d['phases'][e]
        for t in range(1,499):
            if cond(O,A,P,t): S.append(O[t])
    return np.array(S)
closing = lambda O,A,P,t: O[t,67]< -0.015 and (not P[t-1,2]) and O[t,2]-0.8<0.09 and (O[t,65]-O[t,66])>0.03
for nm,d,eps in [('train',tr,range(100)),('target',tg,range(20))]:
    S=select(d,eps,closing)
    for lab,Wx in [('orig',Worig),('A k1.8',WA)]:
        a=policy_act(Wx,S); l0,l1=lift_intent(a)
        print(nm, lab, 'n',len(S),'lift0 %.2f lift1 %.2f a7 %.2f'%(l0.mean(),l1.mean(),a[:,7].mean()))
```
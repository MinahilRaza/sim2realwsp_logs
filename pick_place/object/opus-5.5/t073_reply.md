HYPOTHESIS: The carton is about 3.7 cm shorter. The policy's approach is tuned to the training carton's top: its descent follows proprioception and its close onset follows arm-deceleration and finger-feedback cues, so in about half of target initial states the fingers first close above the shorter carton's top.

A uniform gripper-output shift also advances the release. Recorded training releases over the compartment fall from 95% to 82% (A, −0.3), 69% (A′, −0.5) and 62% (C, −1.0) in the open-loop analysis, so the plain bias version of F1 carries a real risk of dropping the carton early. F2 alone costs much less (95% → 90%). The reluctance to close is needed only while the fingers are open, before the grasp, not while holding. So I will look for an existing hidden unit that already encodes finger state. It should take clearly different values in pre-grasp approach frames (fingers open) and holding frames (about 22 mm), with low spread within each group. Its contribution to the gripper output could then be reweighted so the extra reluctance is about −δ with fingers open and about 0 while holding. I will rank h1 and h0 units by separation, report their current weight to the gripper output, and also check their value with fingers fully closed on air (the retry situation). A unit with separation of several pooled standard deviations would make this targeted edit feasible.

```python
def group_frames(D):
    O=D['obs']; P=D['phases']; A=[];H=[];C=[];Rl=[]
    for i in range(O.shape[0]):
        g=D['phase_first_step'][i,1]; lift=D['phase_first_step'][i,2]
        for t in range(20, (g if g>0 else 200)):
            o=O[i,t]
            if o[60]>=0.035 and np.linalg.norm(o[49:51]-o[7:9])<0.04: A.append(o)
            if o[60]<0.01: C.append(o)
        if lift>0:
            for t in range(lift+1,500):
                if P[i,t-1,1] and P[i,t-1,2]: H.append(O[i,t])
                else: break
    return np.array(A),np.array(H),np.array(C)
A_tr,H_tr,C_tr=group_frames(tr); A_tg,H_tg,C_tg=group_frames(tg)
Aall=np.r_[A_tr,A_tg]; Hall=np.r_[H_tr,H_tg]; Call=np.r_[C_tr,C_tg]
print('frames approach-open',len(Aall),'holding',len(Hall),'closed-on-air',len(Call))
_,_,h0A,_,h1A,_=policy_forward(Worig,Aall); _,_,h0H,_,h1H,_=policy_forward(Worig,Hall); _,_,h0C,_,h1C,_=policy_forward(Worig,Call)
W2o=Worig['W2']
for lab,hA,hH,hC,isH1 in [('h1',h1A,h1H,h1C,True),('h0',h0A,h0H,h0C,False)]:
    sep=(hA.mean(0)-hH.mean(0))/np.sqrt(0.5*(hA.var(0)+hH.var(0))+1e-6)
    order=np.argsort(-np.abs(sep))[:10]
    print(lab,'top units by open-vs-holding separation:')
    for j in order:
        wg=W2o[7,j] if isH1 else np.nan
        print(f'   unit {j:3d} sep {sep[j]:+6.2f} mean open {hA[:,j].mean():+.3f} (sd {hA[:,j].std():.3f}) hold {hH[:,j].mean():+.3f} (sd {hH[:,j].std():.3f}) closed-air {hC[:,j].mean():+.3f} (sd {hC[:,j].std():.3f})  W2[grip] {wg:+.3f}')
```
HYPOTHESIS: The target handle resists turning so at first touch it does not yield under the descending gripper; the fingers, still mostly closed at that moment, are blocked on top of the handle, the policy keeps a7 sign-neutral, so the fingers never straddle the handle (needed to push it down and to hook it for the pull), and the eef is shoved toward the robot and slides off before the latch releases.

Adding unit 29 makes the fingers fully open at first touch in 19/20 episodes (vs 12/20 with H4) but doubles the approach-phase perception side effect (mean arm-action change 0.20 vs 0.08 over t=22–45, with a systematic bias toward the push pattern), so the choice hinges on how large and when that bias occurs and whether a smaller δ29 captures most of the timing benefit. I now compute the time-resolved perturbation (per step t=20–50) for H4, H4+29 at δ=0.15/0.2/0.3, and the corresponding finger opening at first contact, to pick the smallest δ29 that gives the fingers ≥0.035 at contact in nearly all episodes while keeping the approach bias close to H4's level.

```python
def side_effect_timecourse(Wx):
    dA_t=np.zeros(30); n=0
    for e in range(100):
        q,_=predict_grip(Wx,Otr,Atr,e,T=51)
        X=Otr[e,20:50].copy(); X[:,60]=q[19:49]; X[:,61]=-q[19:49]
        dA_t+=np.abs(policy_act(W,X)[:,:7]-Atr[e,20:50,:7]).mean(1); n+=1
    return dA_t/n
cand2={'H4':dict(W,**make_H(0.8,0.3)),'H4+29(0.15)':dict(W,**make_H29(0.8,0.3,0.15)),'H4+29(0.2)':dict(W,**make_H29(0.8,0.3,0.2)),'H4+29(0.3)':dict(W,**make_H29(0.8,0.3,0.3))}
print('time course of approach perturbation |dA| (train, t=20..49, every 3 steps):')
for lab,Wx in cand2.items():
    tcs=side_effect_timecourse(Wx)
    g=[predict_grip(Wx,Otg,Atg,e,T=70)[0][tc[e]-1] for e in range(20)]
    print(f'  {lab:12s} |dA| t20..49: {tcs[::3].round(2)}  mean {tcs.mean():.3f} | grip@contact min {min(g):.3f} frac>=0.035 {np.mean(np.array(g)>=0.035):.2f} frac>=0.03 {np.mean(np.array(g)>=0.03):.2f}')
# a7 by distance bin for the 0.2 variant (train & target) to see where the opening now starts
bin_report(cand2['H4+29(0.2)'],'H4+29(0.2) a7 by distance bin')
```
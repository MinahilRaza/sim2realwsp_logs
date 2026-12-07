HYPOTHESIS: The target's 2-step action delay plus softer arm (kp ≈ 37.5 vs 50) makes the policy's arm loop gain too high. The resulting ~9-step limit cycle wobbles the approach, triggers the gripper at random heights and opens it during hold.

The p variants are refuted: at time-scaled states they hover (vz ≈ 0) at z = -15 to -10 and turn up before closing. Uniform g = 0.45-0.5 keeps descending to z ≈ -5, with the gripper closing at z ≈ -10 to 0 in roughly half of the bin, so closing is a bit late and a hover without closing is possible. Smooth hold states give a negative gripper command in 0-3% of cases, against 20-24% with the oscillation, so a stable arm also fixes the hold. Now I check quasi-static behaviour of u.5: with zero velocity, does the policy still rise when the fingers are closed around the cube and while the cube is being lifted to >0.84? I also test a gripper bias that closes about 15 mm earlier, justified by the 2-step command delay and the slow, dithering-free closing decision. I look for vz > 0 at zero velocity on closed-finger states from the table up to the hold height, and for no hover with open fingers.

```python
Wu=rows(Wo,[.5]*7)
# closed-finger states on the table / lifting (train, matched and all), with velocity & acc zeroed (quasi-static)
X_=tr['obs'].reshape(-1,60); fwX=X_[:,56]-X_[:,57]; zc=X_[:,2]; zr=X_[:,9]
st=set_vel(X_,0.)
def vz_q(Wc,q): 
    a=np.clip(policy_forward(Wc,st[q])[5][:,:7],-1,1); return .141*np.array([(Jac(p)@ai)[2] for p,ai in zip(X_[q][:,10:17],a)])*1e3/20
print('quasi-static vz (mm/step) with fingers closed (.040<fw<.06): cube height band | n | mean vz | frac>0')
closed=(fwX>.038)&(fwX<.06)
for lo,hi in [(.815,.822),(.822,.826),(.826,.830),(.830,.835),(.835,.840),(.840,.846),(.846,.855),(.855,.87)]:
    q=closed&(zc>lo)&(zc<=hi)
    if q.sum()<3: continue
    idx=np.where(q)[0][::max(1,q.sum()//150)]; m_=np.zeros(len(X_),bool); m_[idx]=True
    v=vz_q(Wu,m_); print('  %.3f-%.3f n=%d vz mean %.2f med %.2f frac>0 %.2f'%(lo,hi,m_.sum(),v.mean(),np.median(v),(v>0).mean()))
print('open fingers hovering at z in [-15,0], vel=0 : vz and gripper cmd')
openf=(fwX>.07)
for lo,hi in [(-20,-15),(-15,-10),(-10,-5),(-5,0),(0,5),(5,10)]:
    q=openf&(zr*1e3>lo)&(zr*1e3<=hi); idx=np.where(q)[0][::max(1,q.sum()//150)]; m_=np.zeros(len(X_),bool); m_[idx]=True
    v=vz_q(Wu,m_); g_=policy_forward(Wu,st[m_])[5][:,7]
    for b in (0,.15,.3): print('  z %d..%d vz %.2f  cmd mean %.2f, frac>0 with bias %.2f: %.2f'%(lo,hi,v.mean(),g_.mean(),b,(g_+b>0).mean()),end=' ||')
    print()
# spread of the gripper cmd around the threshold, at z [-20..0] in the slow regime (vel*.5)
X=set_vel(T_[pre&(z*1e3>-20)&(z*1e3<0)],.5); g_=policy_forward(Wu,X)[5][:,7]; print('std of cmd, z -20..0:',g_.std(),'percentiles',np.percentile(g_,[10,25,50,75,90]))
```
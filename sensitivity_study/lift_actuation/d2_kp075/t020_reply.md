HYPOTHESIS: The target's 2-step action delay plus softer arm (kp ≈ 37.5 vs 50) destabilises the feedback loop through mostly joints 0, 2, 4 and 6, and the resulting ~9-step limit cycle wobbles the approach, triggers the gripper at random heights and opens it during hold.

Before saving, two things in my own analysis need correcting or testing. First, the participation numbers: I said joints 0, 2, 4, 6 carry 86-90% of the unstable modes; summing run 16 properly gives 90% (approach), 89% (grasp) and 82% (hold). More important, `pol_gain` zeroes the gain of every saturated action row, and joints 1 and 3 are saturated in 100%/83% of the approach states and 57%/33% of the grasp states, so their near-zero participation there could be an artefact of my own masking. Hold is the only phase where that mask barely applies (0%/5%), and it is also the one with the weakest localisation. I therefore redo the participation with the local gain kept for saturated rows, and on grasp states restricted to those where 1 and 3 are not saturated. Second, the model makes a prediction I have not tested on the recordings: a limit cycle of ~9-10 steps in target and ~2 steps in training, strongest in joints 0, 2, 4, 6. I check that with the spectra of the recorded joint velocities, which the eigenvalue analysis never touched. If joints 1 and 3 turn out to take part once unmasked, or the measured periods disagree, the row selection has to be revisited before anything is saved; run counts and variants tried (48 distinct weight edits printed and compared so far, plus the original) go into the notes either way.

```python
def pol_gain_nomask(W,o):
    h=1e-4*sd; X=np.repeat(o[None],121,0)
    for k in range(60): X[1+k,k]+=h[k]; X[61+k,k]-=h[k]
    y=policy_forward(W,X)[5]; return ((y[1:61]-y[61:])/(2*h[:,None])).T, (np.abs(y[0])>1)
def mode_part2(W,o,held,kp=37.5,delay=2):
    K,_=pol_gain_nomask(W,o); D=featJ(o[10:17],held); Kq=(K@D)[:7]; Kv=K[:7,31:38]; Ka=K[:7,38:45]
    Qv,Qu,Vv,Vu,Av,Au=plant(kp); I=np.eye(7); nb=3+delay; M=np.zeros((7*nb,7*nb)); a_row=np.zeros((7,7*nb)); a_row[:,:7]=Kq; a_row[:,7:14]=Kv; a_row[:,14:21]=Ka
    u=np.zeros((7,7*nb)); u[:,7*(nb-1):]=I
    M[:7,:7]=I; M[:7,7:14]=Qv*I; M[:7]+=Qu*u; M[7:14,7:14]=Vv*I; M[7:14]+=Vu*u; M[14:21,7:14]=Av*I; M[14:21]+=Au*u; M[21:28]=a_row
    for d in range(1,delay): M[21+7*d:28+7*d,21+7*(d-1):28+7*(d-1)]=I
    ev,L,V=sl.eig(M,left=True,right=True); out=np.zeros(7); n=0; rad=np.abs(ev).max()
    for k in range(len(ev)):
        if abs(ev[k])>1.03:
            p=np.abs(L[:,k].conj()*V[:,k]); pj=sum(p[7*b:7*b+7] for b in range(nb)); out+=pj/pj.sum(); n+=1
    return out/max(n,1),n,rad
print('== participation with the gain of saturated rows KEPT')
for nm,S_,held in [('approach',ap,False),('grasp',gr,False),('hold',ho,True)]:
    r=[mode_part2(Wo,o,held) for o in S_]; P_=np.array([x[0] for x in r if x[1]>0])
    print('%-9s'%nm,P_.mean(0),' sum(0,2,4,6)=%.2f  j1+j3=%.2f  rho med %.3f'%(P_.mean(0)[[0,2,4,6]].sum(),P_.mean(0)[[1,3]].sum(),np.median([x[2] for x in r])))
un=[o for o in tr['obs'][:,78:100].reshape(-1,60)[::7] if (np.abs(policy_forward(Wo,o[None])[5][0,[1,3]])<1).all()][:80]
r=[mode_part2(Wo,o,False) for o in un]; P_=np.array([x[0] for x in r if x[1]>0]); print('grasp, only states with j1,j3 unsaturated (n=%d):'%len(un),P_.mean(0),' sum(0,2,4,6)=%.2f j1+j3=%.2f'%(P_.mean(0)[[0,2,4,6]].sum(),P_.mean(0)[[1,3]].sum()))
print('== edited (0,2,4,6 x0.4, 5 x0.5), mask removed: rho')
for nm,S_,held in [('approach',ap,False),('grasp',gr,False),('hold',ho,True)]:
    print('  %-9s orig med %.3f p90 %.3f | edit med %.3f p90 %.3f'%(nm,*[np.percentile([mode_part2(w,o,held)[2] for o in S_],p) for w in (Wo,Wc1) for p in (50,90)]))
print('== recorded joint-velocity spectra (independent of the eigenvalue model): dominant period (steps) and oscillation rms')
def spec(Ob,lo,hi,need):
    E=[e for e in range(Ob.shape[0]) if need(Ob,e)]; S_=np.array([Ob[e,lo:hi,31:38]-Ob[e,lo:hi,31:38].mean(0) for e in E]); n=hi-lo
    w=np.hanning(n)[:,None]; F_=(np.abs(np.fft.rfft(S_*w,axis=1))**2).mean(0); f=np.fft.rfftfreq(n); k0=f>1/25
    return len(E),np.array([1/f[k0][np.argmax(F_[k0,j])] for j in range(7)]),S_.std((0,1))
heldN=lambda Ob,e:(Ob[e,200:400,2]>.83).mean()>.95
for nm,Ob in [('train',tr['obs']),('target',ta['obs'])]:
    print(' %-6s approach t30-80 '%nm,spec(Ob,30,80,lambda O_,e:True)); print(' %-6s hold t200-400 '%nm,spec(Ob,200,400,heldN))
```
HYPOTHESIS: The 2-step action delay destabilises the policy's arm feedback loop (oscillatory mode |λ| ≈ 1.08 at about 0.1 cycles/step in the target vs about 0.99 in training). The arm wobble, through the policy's joint_vel → gripper pathway, triggers early close flickers (grasp too high) and "open" runs during hold (slips and drops).

Reducing how strongly the policy acts stabilises the model. Scaling the 7 arm outputs by 0.7 brings the target oscillatory mode from 1.079 to 0.974 (hold) and from 1.048 to 0.962 (approach), ×0.5 to 0.88/0.89, and ×2 makes it much worse (1.33). Saturation analysis: joint 1's descent command stays saturated after ×0.7 (64% of approach steps have |pre| > 2), but joint 3's median |pre| of 1.11 would drop to about 0.78, so the descent would slow somewhat. Before settling on gain reduction I want to compare a fundamentally different, anticipation-based alternative: a model-based Smith-style predictor. It recovers the action currently being applied from (joint_acc, joint_vel) using the fitted target impedance model (kp 25, kd 10), assumes the two pending actions equal it, and feeds the policy the predicted joint position, velocity and acceleration 2 steps ahead, plus kinematically consistent derived fields. Unlike constant-velocity extrapolation, this predictor is exact for steady motion and accounts for the controller's own decay. I'll fold it into W0/b0 and evaluate it in the linear model, alone and combined with output scaling. If it stabilises the oscillatory band without high-frequency blow-up, it is the better cause-level fix; if not, gain reduction is the way.

```python
def smith_coeffs(kp=25.0, kd=10.0, T=0.05):
    Phi=expm(np.array([[0,1],[-kp,-kd]])*T); f00,f01,f10,f11=Phi[0,0],Phi[0,1],Phi[1,0],Phi[1,1]
    # delta_hat = ca*acc + cv*v
    den=kp*(f00-f01*f10/f11); ca=1/den; cv=(kp*f01/f11+kd)/den
    # express predicted quantities as linear combos of (v, delta)
    # v1 = -f10*d + f11*v ; v2 = -f10*d + f11*v1
    v1=np.array([f11,-f10]); v2=np.array([0,-f10])+f11*v1      # coefficients on (v, d)
    dq2=np.array([f01,(1-f00)])+np.array([0,(1-f00)])+f01*v1   # q2-q
    eT2=np.array([0,-f00])+f01*v1; acc2=-kp*eT2-kd*v2
    # substitute d = ca*acc + cv*v  -> coefficients on (v, acc)
    def sub(c): return np.array([c[0]+c[1]*cv, c[1]*ca])
    return sub(dq2), sub(v2), sub(acc2), (ca,cv)
cq,cvv,cacc,(ca,cv)=smith_coeffs()
print('dq2 = %.4f v + %.5f acc ; v2 = %.4f v + %.4f acc ; acc2 = %.4f v + %.4f acc'%(cq[0],cq[1],cvv[0],cvv[1],cacc[0],cacc[1]))
# sanity: in steady motion acc_ss? check delta recovery on target data vs actual applied 0.05*a[t-3]
o=tg['obs'].astype(np.float64); a=tg['actions'].astype(np.float64)
dh=ca*o[:,3:,38:45]+cv*o[:,3:,31:38]; act=0.05*a[:,:-3,:7]
print('delta recovery corr per joint', [np.corrcoef(dh[...,j].ravel(),act[...,j].ravel())[0,1].round(3) for j in range(7)], 'slope', [(np.polyfit(act[...,j].ravel(),dh[...,j].ravel(),1)[0]).round(2) for j in range(7)])
def build_M_smith(cq,cvv,cacc, fields=('q','cs','eef','g2c','quat','v','acc')):
    M=np.zeros((60,60)); V=np.arange(31,38); A=np.arange(38,45)
    D=np.zeros((7,60)); D[np.arange(7),V]=cq[0]; D[np.arange(7),A]=cq[1]     # dq2 as row-combos of obs
    if 'q' in fields: M[10:17]=D
    if 'cs' in fields: M[17:24]=np.diag(-sbar)@D; M[24:31]=np.diag(cbar)@D
    if 'eef' in fields: M[45:48]=Jeef.T@D
    if 'g2c' in fields: M[7:10]=-Jeef.T@D
    if 'quat' in fields: M[48:52]=Jquat.T@D; M[52:56]=Jqs.T@D
    if 'v' in fields: M[V,V]+=cvv[0]-1; M[V,A]+=cvv[1]
    if 'acc' in fields: M[A,V]+=cacc[0]; M[A,A]+=cacc[1]-1
    return M
Ms=build_M_smith(cq,cvv,cacc)
cands={'orig':Worig,'smith':fold_predictor(Ms),'smith_posonly':fold_predictor(build_M_smith(cq,cvv,cacc,fields=('q','cs','eef','g2c','quat'))),
       'smith+out0.7':scale_out(fold_predictor(Ms),0.7)}
for phase,S in [('hold',Shold_tg),('approach',Sapp_tg)]:
    for nm,W in cands.items(): print(phase,nm,'(drift, osc, high):',eval_bands(W,S,phase,pl))
```
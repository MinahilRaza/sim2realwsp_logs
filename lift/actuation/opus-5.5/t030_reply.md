HYPOTHESIS: The 2-step action delay turns the policy's strong velocity-damping feedback, which in training produces a harmless period-2 dither, into a slow, mildly unstable oscillation (period about 9-12 steps). This wobble, together with the early, high grasp, causes low holds, slips and missed grasps; the halved stiffness on its own is benign.

The linearized closed-loop model reproduces both observed behaviours from first principles. With the training plant, the dominant hold-phase mode sits at 0.46-0.48 cycles/step (Nyquist dither, observed lag-1 autocorrelation of -0.7). With the target plant it moves to 0.08-0.11 cycles/step with |λ| about 1.05-1.08, unstable in about 90% of states (observed period about 12 steps). Splitting the change: delay alone gives an unstable slow mode (|λ| 1.2-1.26, 0.13-0.14 cycles/step), while kp = 25 alone is stable (|λ| 0.97). So the delay is the destabilising factor and the lower stiffness partly mitigates it. One consequence is that simply restoring the action gain (×2) should make things worse. Since the model is now validated, I'll use it to compare candidate edits on hold and approach states. The candidates are (a) the position look-ahead τ = 0.1 s folded into W0/b0, (b) look-ahead plus velocity extrapolation from joint_acc, and (c) action-gain scaling ×2. I'll first check that the model also reproduces the approach-phase oscillation frequency. An edit is promising if it brings the target slow mode inside the unit circle without creating a new unstable mode.

```python
qall=np.concatenate([obs_tr[:,10:17],obs_tg[:,10:17]]); sbar=np.sin(qall).mean(0); cbar=np.cos(qall).mean(0)
def build_M(tau=0.1, tau_v=0.0, fields=('q','cs','eef','g2c','quat','grip')):
    M=np.zeros((60,60)); v=np.arange(31,38); acc=np.arange(38,45)
    for j in range(7):
        if 'q' in fields: M[10+j,v[j]]=tau
        if 'cs' in fields: M[17+j,v[j]]=-sbar[j]*tau; M[24+j,v[j]]=cbar[j]*tau
        if tau_v: M[31+j,acc[j]]=tau_v
    if 'eef' in fields: M[45:48,v]=tau*Jeef.T
    if 'g2c' in fields: M[7:10,v]=-tau*Jeef.T
    if 'quat' in fields: M[48:52,v]=tau*Jquat.T; M[52:56,v]=tau*Jqs.T
    if 'grip' in fields: M[56,58]=tau; M[57,59]=tau
    return M
def fold_predictor(M, W=None):
    W={k:v.copy() for k,v in (W or Worig).items()}
    A=(M*s[None,:])/s[:,None]; c=(M@mu)/s
    W0=W['W0'].copy(); W['W0']=W0+W0@A; W['b0']=W['b0']+W0@c; return W
def scale_out(W, k, rows=range(7)):
    W={kk:v.copy() for kk,v in W.items()}; r=list(rows); W['W2'][r]*=k; W['b2'][r]*=k; return W
Sapp_tr=phase_states(tr,range(40),'approach'); Sapp_tg=phase_states(tg,range(20),'approach')
cands={'orig':Worig,'look0.1':fold_predictor(build_M(0.1)),'look0.1+v':fold_predictor(build_M(0.1,tau_v=0.05)),'gain2':scale_out(Worig,2.0)}
pl={'train':plants['train'],'target':plants['target']}
for phase,S in [('hold',Shold_tg),('approach',Sapp_tg)]:
    for nm,W in cands.items():
        R=analyze(W,S,phase,pl,nsamp=100)
        print(phase,nm,{k:(np.median(v[:,0]).round(3),np.median(v[:,1]).round(3),(v[:,0]>1).mean().round(2)) for k,v in R.items()})
```
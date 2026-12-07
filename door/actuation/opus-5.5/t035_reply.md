HYPOTHESIS: The 2-step action latency and the softer servo (kp 50→25, kd 14→10) make the policy's joint-velocity/acceleration feedback too strong for the target arm, causing oscillation, slower posture correction, null-space drift, and a stall at the latch. Halving how strongly the arm pathway reads joint motion restores the training dynamics, but halving the raw inputs also changes the gripper decision, which the servo change doesn't affect.

The gripper side effect of input-level scaling is material. On training trajectories the original policy's integrated gripper command closes gradually through the turn (predicted command width 0.053 → 0.044 → 0.027 → 0.016 m, tracking the observed slow closing). F1 instead commands a fully closed gripper right after contact (0.016 m at handle 0.05–0.5, ~0 after). Clamping the lever early changes the contact the policy was trained with, so this is an unjustified change. The physical change only affects the arm, so the edit should reduce the velocity reading in the pathway to the arm outputs and leave the gripper's reading intact. To see whether that is possible, I'll localize where velocity/acceleration information flows. For each first-layer unit I'll compute its velocity/acc-driven pre-activation contribution and the downstream sensitivity of the arm outputs vs the gripper output to that unit, on turn and reach states. If arm- and gripper-relevant velocity units are largely distinct, a unit-selective column scaling can target the arm pathway.

```python
def unit_flow(W,X):
    x,pre0,h0,pre1,h1,out=policy_forward(W,X)
    vcols=np.r_[vel,acc]
    vdrive=x[:,vcols]@W['W0'][:,vcols].T          # (N,256) velocity part of pre0
    d0=1-h0**2; d1=1-h1**2
    # d out / d pre0_k = W2 diag(d1) W1 diag(d0)
    G=np.einsum('oj,nj,jk,nk->nok',W['W2'],d1,W['W1'],d0)   # (N,8,256)
    unsat=(np.abs(out)<1)
    arm=np.abs(G[:,:7,:]*vdrive[:,None,:]*unsat[:,:7,None]).sum(1).mean(0)
    grip=np.abs(G[:,7,:]*vdrive*unsat[:,7:8]).mean(0)
    return arm,grip,np.abs(vdrive).mean(0)
Xmix=np.concatenate([Xs,Xr,Otr[:,:-2][pm['pull']][rng.choice(pm['pull'].sum(),300,replace=False)]])
arm_i,grip_i,vd=unit_flow(Worig,Xmix)
print('total arm vel-flow',arm_i.sum().round(2),' grip vel-flow',grip_i.sum().round(2))
order=np.argsort(-arm_i)
ca=np.cumsum(arm_i[order])/arm_i.sum(); cg=np.cumsum(grip_i[order])/grip_i.sum()
for k in [5,10,20,40,80,160]: print(f'top {k} arm-vel units: {ca[k-1]:.2f} of arm flow, {cg[k-1]:.2f} of grip flow')
ratio=arm_i/(arm_i.sum())/(grip_i/grip_i.sum()+1e-9)
print('corr(arm_i, grip_i) across units', np.corrcoef(arm_i,grip_i)[0,1].round(3))
# selectivity: units with high arm share and low grip share
sel=np.argsort(-(arm_i/arm_i.sum()-grip_i/grip_i.sum()))
cs_a=np.cumsum(arm_i[sel])/arm_i.sum(); cs_g=np.cumsum(grip_i[sel])/grip_i.sum()
for k in [20,40,60,80,120]: print(f'top {k} selective units: {cs_a[k-1]:.2f} arm flow, {cs_g[k-1]:.2f} grip flow')
```
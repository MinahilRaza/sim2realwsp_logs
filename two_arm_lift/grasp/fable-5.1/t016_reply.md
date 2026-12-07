HYPOTHESIS: The network's lift trigger reads robot0's finger velocity ("stopped") and finger position ("closed enough"); the half-speed target gripper spends twice as long in the near-closed, slow-moving region, so the trigger fires 3-6 steps before contact; velocity rescaling alone (k≈2) halves but does not remove the premature lift, so the position reading also needs lag compensation.

With k = 2 the target's pre-contact lift output drops from ~1.5-2 to ~0.7-1.4 but stays above the training reference (0.2-0.55 at 4-6 steps before contact) and still produces lifting joint-1 actions (−0.5 to −1.0) on some steps; k = 3 matches the reference better but perturbs other phases more. Before choosing, I map the trigger's 2-D dependence: at the target's pre-contact steps I scan finger position q ∈ {0.035…0.012} and finger velocity v ∈ {0, −0.033, −0.066} and record the lift output. This tells me how much a perceived-position shift (lag compensation q' = q − τ·v, which vanishes once the fingers stop) would help versus pure velocity scaling, and which combination restores the training-like "low until contact" profile.

```python
# pre-contact target observations: steps contact-6..contact-1 after close command
P=[]
for j in range(20):
    c=int(T_tg.close0[j]); ct=contact_step(tg['obs'],j,T_tg)
    if c<0 or ct<0 or ct-c<4: continue
    for t in range(max(c,ct-6), ct): P.append(tg['obs'][j][t])
P=np.array(P); print('n pre-contact target obs', len(P), 'orig mean lift proj', lift_proj(act(W,P))[:,0].mean().round(2), 'orig mean joint1 a', act(W,P)[:,1].mean().round(2))
print('lift proj (mean) as function of q (rows) and v (cols: 0, -0.033, -0.066, -0.10)')
for q in [0.035,0.03,0.025,0.02,0.015,0.012]:
    row=[]
    for v in [0.0,-0.033,-0.066,-0.10]:
        P2=P.copy(); P2[:,F['robot0_gripper_qpos']]=[q,-q]; P2[:,F['robot0_gripper_qvel']]=[v,-v]
        row.append(lift_proj(act(W,P2))[:,0].mean())
    print(f'q={q:.3f}', np.round(row,2))
# same for training pre-contact obs for reference (with actual values)
Ptr=[]
for e in range(100):
    c=int(T_tr.close0[e]); ct=contact_step(tr['obs'],e,T_tr)
    if c<0 or ct<0 or ct-c<4: continue
    for t in range(max(c,ct-6), ct): Ptr.append(tr['obs'][e][t])
Ptr=np.array(Ptr); print('train pre-contact: n', len(Ptr), 'mean lift proj', lift_proj(act(W,Ptr))[:,0].mean().round(2), 'mean joint1 a', act(W,Ptr)[:,1].mean().round(2))
print('train pre-contact q,v distribution: q mean %.4f, v mean %.4f ; target: q mean %.4f v mean %.4f'%(fld(Ptr,'robot0_gripper_qpos')[:,0].mean(), fld(Ptr,'robot0_gripper_qvel')[:,0].mean(), fld(P,'robot0_gripper_qpos')[:,0].mean(), fld(P,'robot0_gripper_qvel')[:,0].mean()))
# effect of lag compensation tau and scaling k combos on target pre-contact obs
sq=np.sqrt(var[65]+eps); sv=np.sqrt(var[67]+eps)
def edit_combo(k, tau):
    Wd={n: W[n].copy() for n in NAMES}
    for qc,vc in [(65,67),(66,68)]:
        # perceived v' = k v ; perceived q' = q - tau*v
        Wd['W0'][:,vc] = k*W['W0'][:,vc] - tau*np.sqrt(var[vc]+eps)/np.sqrt(var[qc]+eps)*W['W0'][:,qc]
        Wd['b0'] += W['W0'][:,vc]*(k-1)*mu[vc]/np.sqrt(var[vc]+eps) - tau*mu[vc]/np.sqrt(var[qc]+eps)*W['W0'][:,qc]
    return Wd
print('target pre-contact mean lift proj / joint1 action for (k, tau):')
for k in [1.0,2.0,3.0]:
    for tau in [0.0,0.1,0.2,0.3]:
        Wk=edit_combo(k,tau); a=act(Wk,P); atr=act(Wk,Ptr)
        print(f'k={k} tau={tau}: target lift {lift_proj(a)[:,0].mean():5.2f} j1 {a[:,1].mean():5.2f} frac j1<-0.5 {(a[:,1]<-0.5).mean():.2f} | train pre-contact lift {lift_proj(atr)[:,0].mean():5.2f} j1 {atr[:,1].mean():5.2f} frac j1<-0.5 {(atr[:,1]<-0.5).mean():.2f}')
```
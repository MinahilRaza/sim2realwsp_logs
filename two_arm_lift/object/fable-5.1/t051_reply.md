HYPOTHESIS: The pot body is 1.2× larger so the handle loop/rim is 2.8 cm higher; the policy's early descent is an open-loop (velocity-driven) motion that brings the fingertips to ≈0.96 m while still well inboard of the bar — in training that clears the rim/loop by ~2 cm, in the target it lands the fingers on the loop and the arm stalls in contact.

The ablations show the arm commands depend mostly on joint velocities (momentum-like feed-forward), the relative handle vectors (horizontal servoing), and gripper state, and essentially not on Cartesian heights; matched episodes follow identical absolute paths until the fingers touch (seed 3 arm0: both envs at z≈0.99 at t=10 and 0.978 at t=15; the training loop top is at 0.94, the target loop at 0.958). So the fix should slow/raise the approach descent so that the eef is ≥3 cm higher when passing over the loop, while leaving the final descent onto the bar (relative-vector driven) intact. I now decompose the output: per hidden unit, its contribution to the intended vertical eef motion during the approach (J·0.05·W2[:,u]·h1[u]) in both arms, and its phase specificity (activation in approach vs grasp/lift/hold states of the training rollouts). Finding a few units that drive descent mainly during the approach would give a targeted, justifiable W2 edit; if the descent is spread over many units with no phase specificity, I will consider a bias-side alternative instead.

```python
W=current_weights()
# hidden activations on target approach states
x,pre0,h0,pre1,h1,out = policy_forward(W,O)
# per-state Jacobians (true config)
J0=np.array([jac(O[n,19:26],B0,np.pi/2) for n in range(len(O))]); J1=np.array([jac(O[n,69:76],B1,-np.pi/2) for n in range(len(O))])
# unit contributions to z-motion: c[n,u] = (J0[n] @ 0.05*W2[0:7,u]) [2] * h1[n,u]
cz0 = np.einsum('nk,ku->nu', J0[:,2,:], 0.05*W['W2'][0:7,:]) * h1
cz1 = np.einsum('nk,ku->nu', J1[:,2,:], 0.05*W['W2'][8:15,:]) * h1
bz0 = (J0[:,2,:]@(0.05*W['b2'][0:7])).mean(); bz1=(J1[:,2,:]@(0.05*W['b2'][8:15])).mean()
print('bias z contribution mm/step arm0 %.2f arm1 %.2f ; sum of units arm0 %.2f arm1 %.2f'%(1000*bz0,1000*bz1,1000*cz0.sum(1).mean(),1000*cz1.sum(1).mean()))
# phase specificity from training rollouts: states before first reach (approach), grasp states (grasp0&grasp1), lift states
Otr=o_tr.reshape(-1,119); ph=tr['phases'].reshape(-1,6)
_,_,_,_,h1tr,_=policy_forward(W,Otr)
tt=np.tile(np.arange(500),100)
pf=tr['phase_first_step']
appr = np.repeat(np.minimum(np.where(pf[:,0]>0,pf[:,0],500),np.where(pf[:,1]>0,pf[:,1],500)),500) > tt
appr &= tt>=5
grasping = ph[:,2]&ph[:,3]&~ph[:,4]
holding = ph[:,5]
print('n approach',appr.sum(),'grasping',grasping.sum(),'holding',holding.sum())
m_ap=h1tr[appr].mean(0); m_gr=h1tr[grasping].mean(0); m_ho=h1tr[holding].mean(0)
order0=np.argsort(cz0.mean(0))[:12]; order1=np.argsort(cz1.mean(0))[:12]
print('arm0: most negative-z units (mean contribution mm/step on target approach), act: approach/grasp/hold means (train)')
for u in order0: print(u, round(1000*cz0[:,u].mean(),2), 'act', round(m_ap[u],2), round(m_gr[u],2), round(m_ho[u],2))
print('arm1:')
for u in order1: print(u, round(1000*cz1[:,u].mean(),2), 'act', round(m_ap[u],2), round(m_gr[u],2), round(m_ho[u],2))
```
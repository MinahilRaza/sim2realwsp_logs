HYPOTHESIS: The network times the lift on robot0's finger velocity (it lifts when the fingers stop moving, which in training means they have closed on the handle); in the target robot0's fingers close at ~half speed (qvel ≈ −0.03 vs −0.05…−0.07 m/s), so the network reads them as nearly stopped and lifts 4-6 steps before contact, pulling the gripper off the handle or catching it marginally.

The step-by-step traces confirm it: in training the robot0 lift output jumps to ~3 exactly when the finger velocity drops to ~0 at q ≈ 0.013-0.015 (seed 65 step 52, seed 72 step 34, seed 79 step 52), whereas in the target it rises to 2-4 while q is still 0.022-0.028 and moving at −0.03 m/s (seed 65 steps 49-51, seed 72 step 35-37, seed 79 steps 49-50), and the eef rises 1.7-2.2 cm before the fingers reach the bar. The causal fix is to make the network read robot0's finger velocity as it would in training: scale the two robot0_gripper_qvel input columns of W0 by k ≈ 1/0.55 ≈ 1.8 (with the exact bias correction for the small normalisation mean). I now compute, for k ∈ {1, 1.5, 1.8, 2.0, 2.5}, the lift output during the target closing phase (should stay low until the fingers stop) and the action changes on the training rollouts by phase (should be small outside the closing phase).

```python
cols=list(range(F['robot0_gripper_qvel'].start, F['robot0_gripper_qvel'].stop)); print('qvel cols', cols, 'clip_obs', cl)
def edit_qvel(k):
    Wd={n: W[n].copy() for n in NAMES}
    for j in cols:
        Wd['b0'] += W['W0'][:,j]*(k-1)*mu[j]/np.sqrt(var[j]+eps)
        Wd['W0'][:,j] = k*W['W0'][:,j]
    return Wd
def contact_step(obs,e,T):
    q=fld(obs[e],'robot0_gripper_qpos')[:,0]; c=int(T.close0[e])
    for t in range(c, 499):
        if q[t]<0.0155: return t
    return -1
print('TARGET: mean robot0 lift projection during closing phase [close0, contact-2] and in 3 steps after contact, per k')
for k in [1.0,1.5,1.8,2.0,2.5,3.0]:
    Wk=edit_qvel(k); pre=[]; post=[]; a1pre=[]
    for j in range(20):
        c=int(T_tg.close0[j]); ct=contact_step(tg['obs'],j,T_tg)
        if c<0 or ct<0 or ct-c<4: continue
        lp=lift_proj(act(Wk,tg['obs'][j][c:ct+4])); a=act(Wk,tg['obs'][j][c:ct+4])
        pre.append(lp[:ct-c-2,0].mean()); post.append(lp[ct-c:,0].mean()); a1pre.append(a[:ct-c-2,1].mean())
    print(f'k={k}: pre-contact lift proj {np.mean(pre):5.2f} (joint1 a {np.mean(a1pre):5.2f}), post-contact {np.mean(post):5.2f}, n={len(pre)}')
print('TRAIN same statistic')
for k in [1.0,1.8,2.5]:
    Wk=edit_qvel(k); pre=[]; post=[]
    for e in range(100):
        c=int(T_tr.close0[e]); ct=contact_step(tr['obs'],e,T_tr)
        if c<0 or ct<0 or ct-c<4: continue
        lp=lift_proj(act(Wk,tr['obs'][e][c:ct+4])); pre.append(lp[:ct-c-2,0].mean()); post.append(lp[ct-c:,0].mean())
    print(f'k={k}: pre-contact {np.mean(pre):5.2f}, post-contact {np.mean(post):5.2f}, n={len(pre)}')
# action changes on training rollouts by phase
A0=act(W, tr['obs'].reshape(-1,119)).reshape(100,500,16)
for k in [1.5,1.8,2.0,2.5]:
    Ak=act(edit_qvel(k), tr['obs'].reshape(-1,119)).reshape(100,500,16); d=np.abs(Ak-A0)
    m_pre=[];m_cl=[];m_post=[]
    for e in range(100):
        c=int(T_tr.close0[e]); f=int(T_tr.fing0[e])
        if c<0 or f<0: continue
        m_pre.append(d[e,:c].mean()); m_cl.append(d[e,c:f+3].mean()); m_post.append(d[e,f+3:].mean())
    print(f'k={k}: mean|da| train pre-close {np.mean(m_pre):.3f}, closing {np.mean(m_cl):.3f}, after {np.mean(m_post):.3f}; overall max {d.max():.2f}, frac steps |da|>0.2 {(d>0.2).mean():.4f}')
```
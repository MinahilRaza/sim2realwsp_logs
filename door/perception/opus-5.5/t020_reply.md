HYPOTHESIS: The constant +1 cm world-x offset of the target's handle_pos sensor is the main cause of failure: it biases the approach and turning set points and flips the gripper command. The 3 mm white noise is a smaller zero-mean effect that Fix A (input re-calibration) leaves in place.

The geometry model for Fix B (handle ≈ door + c0 + c1·hinge + c2·handle_qpos, the best layer 0 can represent from clean inputs) has large, mostly systematic residuals. They are 7.0/4.6/0.5 mm std in the approach phase (max 14.5 mm in x), 12.8/6.0/7.5 mm while turning, and 8.6/10.4/5.2 mm while pulling, with per-episode constant parts of 6.6/8.8/2.9 mm. That is about as large as the 10 mm bias being fixed, and systematic rather than white, so I expect Fix B to be clearly worse. A blend weighting the two error sources by inverse variance would put only about 15% weight on the door estimate. To give actual numbers, I'll evaluate four input pathways on 762 target pre-contact states with known truth: original, Fix A, Fix B, and a blend (85% calibrated sensor, 15% door estimate). For each I'll compute the systematic action error, the rms error, a[7] sign flips and the implied eef drift. On all 50,000 training states (clean truth) I'll compute the per-episode systematic error of Fix B and the blend by phase, and Fix A's training-env error (a −1 cm shift).

```python
def door_est(O):
    off_hat=np.c_[np.ones(len(O)),O[:,6],O[:,13]]@C
    return O[:,0:3]+off_hat
def eff_obs(O, mode, alpha=0.15, delta=np.array([0.01,0,0])):
    O2=O.copy()
    if mode=='orig': return O2
    hcal=O[:,3:6]-delta
    if mode=='A': h=hcal
    elif mode=='B': h=door_est(O)
    elif mode=='blend': h=(1-alpha)*hcal+alpha*door_est(O)
    O2[:,3:6]=h; O2[:,10:13]=h-O[:,49:52]; return O2
# target pre-contact states with truth
Otg_pre=[];Oclean=[]
for i in range(20):
    o=o_tg[i]; m=(np.abs(o[:,13])<0.02)&(np.abs(o[:,6])<0.005); m[60:]=False
    Otg_pre.append(o[m]); Oclean.append(clean_obs(o[m],i))
Otg_pre=np.concatenate(Otg_pre);Oclean=np.concatenate(Oclean); Ac=policy_act(W,Oclean)
print('TARGET pre-contact (truth known):')
for mode in ['orig','A','B','blend']:
    d=policy_act(W,eff_obs(Otg_pre,mode))-Ac
    print(f' {mode:6s} sys',d.mean(0).round(3),'rms',np.sqrt((d**2).mean()).round(3),'a7flip %.3f'%(np.sign(Ac[:,7])!=np.sign(Ac[:,7]+d[:,7])).mean(),
          'drift mm/step',(J@(d[:,:7].mean(0)*g_ss)*1000).round(3))
# TRAINING states, clean truth: per-episode systematic error by phase for B and blend; A as -1cm shift
print('TRAIN env (clean sensor):')
A_tr=policy_act(W,Otr)
for mode in ['A','B','blend']:
    O_eff = eff_obs(Otr,mode,delta=np.array([0.01,0,0])) if mode!='blend' else eff_obs(Otr,'blend')
    d=(policy_act(W,O_eff)-A_tr)
    out=[]
    for p in ['approach','turn','pull']:
        m=php==p; dd=d.reshape(100,500,8); mm=m.reshape(100,500)
        ep_sys=np.array([np.abs(dd[e][mm[e]].mean(0)) for e in range(100) if mm[e].sum()>3])
        out.append(f'{p}: per-ep |sys| mean {ep_sys.mean():.3f}, rms {np.sqrt((d[m]**2).mean()):.3f}, a7flip {(np.sign(A_tr[m,7])!=np.sign(A_tr[m,7]+d[m,7])).mean():.3f}')
    print(' ',mode,' | '.join(out))
```
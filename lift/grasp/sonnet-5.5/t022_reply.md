HYPOTHESIS: the target cube is heavier, and the policy's hold-phase behaviour is dominated by a high-gain feedback loop on joint_acc and joint_vel (ablating either changes hold actions by about 0.33-0.36 rms, far more than any position input), so the hold is a jittery limit cycle, not a smooth hold.

The replay error of 1.77 is most likely just the missing clip (policy_forward returns the pre-clip output); I'll confirm this. The ablation shows that in the hold phase the position inputs barely matter (rms about 0.1), while joint_vel and joint_acc control the output. The hold-phase action std is 0.4-0.9 per joint, i.e. strong chatter. I'll check the replay with clipping, then compare the chatter amplitude (action std, joint_acc std, joint_vel std) in the held phase between the target and the training twins, and its autocorrelation, to see whether the loop behaves differently with the extra load.

```python
chk = np.clip(policy_forward(Wd, O_all[:20000])[-1], -1, 1)
print('replay max err after clip', np.abs(chk - tr['actions'].reshape(-1,8)[:20000]).max())
# chatter statistics in held phase, matched eps
def chat(d, eps, t0=200):
    A_ = np.concatenate([d['actions'][e,t0:,:] for e in eps]); O_ = np.concatenate([d['obs'][e,t0:] for e in eps])
    return A_.std(0), O_[:,38:45].std(0), O_[:,31:38].std(0)
for name,d in [('train(matched)',tr),('target',tg)]:
    a,acc,vel = chat(d, ok_eps)
    print(name, 'act std', a.round(3), '\n    acc std', acc.round(3), '\n    vel std', vel.round(4))
# lag-1 autocorrelation of arm actions in held phase
def ac1(d, eps, j, t0=200):
    x = np.concatenate([d['actions'][e,t0:,j]-d['actions'][e,t0:,j].mean() for e in eps]); 
    num = sum(((d['actions'][e,t0+1:,j]-d['actions'][e,t0:,j].mean())*(d['actions'][e,t0:-1,j]-d['actions'][e,t0:,j].mean())).sum() for e in eps)
    return num/ (x**2).sum()
print('lag1 autocorr joint2 act: tr %.2f tg %.2f ; joint3: tr %.2f tg %.2f'%(ac1(tr,ok_eps,2),ac1(tg,ok_eps,2),ac1(tr,ok_eps,3),ac1(tg,ok_eps,3)))
e=2; print('sample hold-phase joint2 actions tr', A_tr[e,300:318,2].round(2)); print('                                  tg', A_tg[e,300:318,2].round(2))
print('sample joint2 acc tr', O_tr[e,300:318,40].round(2)); print('            tg', O_tg[e,300:318,40].round(2))
```
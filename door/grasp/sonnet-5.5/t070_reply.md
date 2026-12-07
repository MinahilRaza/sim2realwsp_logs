HYPOTHESIS: the lag episodes are ones where finger 0 is pinned closed by contact at the moment the hand arrives, because the policy starts opening only after arrival (gripper still closed at arrival: c ≈ +0.4 to +0.8, q0 ≈ 0.003 in all episodes) while the hand keeps pushing +x; the target's weaker finger cannot open against that contact load, whereas the training finger can.

This reframes the failure. Opening starts after arrival in every episode (c_arr 0.67 in normal episodes vs 0.28–0.37 in lag ones, q0 ≈ 0.003 in both), so the finger has to open during the sweep. In ep 7 and 16 the finger 0 stays at 0 while finger 1 opens to −0.037, i.e. finger 0 is pinned closed while the hand pushes on. The right behaviour is for the push to ease off while the two fingers disagree. The position-shear edit A only partly does this (ep 5: push 21 → 18 mm/step) because the position channel is constrained by the hold phase. The velocity channels offer a way around that constraint: in symmetric opening qvel0 = −qvel1, in a lag qvel0 = 0 while qvel1 is still moving, and in hold both are 0, so a velocity shear qvel1' = qvel1 − γ_v·(qvel0 + qvel1) is neutral in symmetric phases and in hold, and acts exactly while one finger is stuck. I'll evaluate A alone and A + velocity shear (γ_v = 1) on the first 15 steps after arrival, separately for the lag and non-lag target episodes and for training. In non-lag episodes the commands should barely change, and in lag episodes the +x push should fall and a7 become more negative.

```python
import numpy as np
np.set_printoptions(linewidth=220, precision=3, suppress=True)
def make_edit3(gamma, delta, gamma_v, delta_v=0.0):
    W=make_edit2(gamma,delta)
    mu62,mu63=mu[62],mu[63]
    v0=W['W0'][:,62].copy(); v1=W['W0'][:,63].copy()
    coef=delta_v*v0/sg[62]+gamma_v*v1/sg[63]
    W['W0'][:,62]=v0*(1-delta_v)-gamma_v*v1*sg[62]/sg[63]
    W['W0'][:,63]=v1*(1-gamma_v)-delta_v*v0*sg[63]/sg[62]
    W['b0']=W['b0']-coef*(mu62+mu63)
    return W
WA=make_edit2(0.296,0.0); WAV=make_edit3(0.296,0.0,1.0)
# equivalence check for velocity shear
X=O_tg[7,30:90]; Y=X.copy(); sv=X[:,62]+X[:,63]; Y[:,63]=X[:,63]-1.0*sv; Y[:,61]=X[:,61]-0.296*(X[:,60]+X[:,61])
print('equiv check velocity shear:',np.abs(policy_act(WAV,X)-policy_act(W0,Y)).max())
def arr_time(O,e):
    idx=np.where((O[e,:,10]>=0.015)&(np.arange(500)>20))[0]; return idx[0] if len(idx) else 40
def eval_set(O,eps,tag):
    print(tag)
    for e in eps:
        ta=arr_time(O,e); X=O[e,ta:ta+16]
        a0=policy_act(W0,X); a1=policy_act(WA,X); a2=policy_act(WAV,X)
        print('  ep %2d ta %3d  x-push mm/step: orig %6.1f  A %6.1f  A+V %6.1f | a7: orig %+.2f A %+.2f A+V %+.2f | y push orig %6.1f A+V %6.1f'%(e,ta,cart_cmd(a0).mean(0)[0],cart_cmd(a1).mean(0)[0],cart_cmd(a2).mean(0)[0],a0[:,7].mean(),a1[:,7].mean(),a2[:,7].mean(),cart_cmd(a0).mean(0)[1],cart_cmd(a2).mean(0)[1]))
eval_set(O_tg,[5,6,7,14,16],'TARGET lag eps (smin<-0.006)')
eval_set(O_tg,[0,1,2,3,4,8,10,11,12,13,15,17,18,19],'TARGET non-lag eps')
# training: all 100, mean change over the same window; split by lag
lagtr=[7,9,47,53,56]; nontr=[e for e in range(100) if e not in lagtr]
def window_change(O,eps,W):
    d=[]
    for e in eps:
        ta=arr_time(O,e); X=O[e,ta:ta+16]; a0=policy_act(W0,X); a1=policy_act(W,X); d.append([cart_cmd(a1-a0).mean(0)[0],(a1-a0)[:,7].mean(),np.abs(a1-a0)[:,:7].mean()])
    return np.array(d).mean(0)
for nm,W in [('A',WA),('A+V',WAV)]:
    print(nm,'TRAIN non-lag eps: mean d(x push) %.2f mm/step, d a7 %+.3f, mean|d joints| %.4f'%tuple(window_change(tr['obs'],nontr,W)),
          '| TRAIN lag eps: d(x) %.2f, d a7 %+.3f, |dj| %.4f'%tuple(window_change(tr['obs'],lagtr,W)),
          '| TARGET non-lag: %.2f %+.3f %.4f'%tuple(window_change(O_tg,[0,1,2,3,4,8,10,11,12,13,15,17,18,19],W)))
```
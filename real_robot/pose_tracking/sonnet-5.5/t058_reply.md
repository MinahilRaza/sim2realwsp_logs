HYPOTHESIS: The oscillation comes from instantaneous velocity feedback meeting about 50 ms of extra lag; the remaining static error is the policy's aiming bias with the body frozen.

Gross failures begin at an error gain of 1.4 (1 in 100 far goals) and reach 6 at 1.5, while 1.3 and below have none, so 1.3 is the ceiling. The 1.3 gain with the 1.5 cm lower virtual goal is strong: new goals 188/200 and 150/150, library 96, far goals 46/100 against 14 for the original, and no gross failures. To set the virtual goal from broad evidence rather than the four recorded goals, I will measure the mean and spread of the static error vector over every goal set, split by reach, with the velocity and gain edits only.

```python
Dg = edit_err(1.3, Dw)
allsets = {'library96':(None,None), 'new200':(Gn,start), 'new150':(Gm,np.random.default_rng(5).integers(0,100,150)), 'far100':(Gf,rf)}
E_all=[];R_all=[]
for name,(G,rows) in allsets.items():
    if G is None:
        o=simulate_tr(Dg, noise=0.0); G=init_tr['tgt'][tr['goal_id']<0]; q=o['Q'][350:400].mean(0)[tr['goal_id']<0]
    else:
        ini=make_init(init_tr,G,rows); o=simulate_tr(Dg, init=ini, idx=np.arange(len(G)), noise=0.0); q=o['Q'][350:400].mean(0)
    e=G-fk_batch(np.c_[q,np.zeros(len(G))]); m=np.linalg.norm(e,axis=1)<0.15
    E_all.append(e[m]); R_all.append(np.linalg.norm(G[m]-sh,axis=1))
    print(f"{name:10s} n={m.sum():3d} mean e {np.round(e[m].mean(0),4)} median {np.round(np.median(e[m],0),4)} std {np.round(e[m].std(0),4)}")
E_all=np.concatenate(E_all); R_all=np.concatenate(R_all)
print('ALL mean', np.round(E_all.mean(0),4), 'median', np.round(np.median(E_all,0),4))
for lo,hi in [(0,0.6),(0.6,0.8),(0.8,0.9),(0.9,1.2)]:
    m=(R_all>=lo)&(R_all<hi); print(f' reach {lo}-{hi} n={m.sum()} median e', np.round(np.median(E_all[m],0),4))
rec_lib=errs_rec; print('recorded training data (library goals, original policy) median e', np.round(np.median(rec_lib,0),4))
print('recorded target late mean e (4 goals, 20 rollouts)', np.round(np.mean([tg['obs'][i,tg['length'][i]-100:tg['length'][i]][:,OBS_FIELDS['hist5_err5']].mean(0)/5 for i in range(20)],0),4))
```
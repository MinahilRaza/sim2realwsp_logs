HYPOTHESIS: The oscillation comes from instantaneous velocity feedback meeting about 50 ms of extra lag; the standing misses come from weak position-error feedback.

Counted over 300 start-goal pairs in both surrogates, deep approaches to the body stay rare at every gain: 1-3 per set, against 1-2 for the original. Success that also stays clear of the body still improves with gain on new goals (162, 174, 177 for gains 1.0, 1.3, 1.5). In the four-goal chain the low-pass edit with error gain makes goals 1-3 succeed with 1-1.5 cm of margin, whereas without the gain goal 3 sits 3 mm from the limit. Goal 0 still misses by about 1 cm, so I will check whether it belongs to a general pattern (under-reaching far goals) that a physically motivated edit could address, by relating the late error's radial part to goal distance over the 200 new goals.

```python
sh=np.array([0.292,0.0,0.188])
o3=simulate_tr(E13, init=init_new, idx=np.arange(200), noise=0.0)
w=slice(350,400)
tipf=fk_batch(np.c_[o3['Q'][w].mean(0), np.zeros(200)])
e=Gn-tipf
r=np.linalg.norm(Gn-sh,axis=1); u=(Gn-sh)/r[:,None]
er=(e*u).sum(1); en=np.linalg.norm(e,axis=1)
for lo,hi in [(0,0.5),(0.5,0.65),(0.65,0.8),(0.8,0.9),(0.9,1.2)]:
    m=(r>=lo)&(r<hi)
    if m.sum(): print(f"reach {lo}-{hi}: n={m.sum()} radial err med {np.median(er[m]):.3f}  |err| med {np.median(en[m]):.3f} frac<0.05 {(en[m]<0.05).mean():.2f}  mean err xyz {np.round(e[m].mean(0),3)}")
g0n=tg['obs'][0,0,OBS_FIELDS['hist5_target_b']]
print('goal 0 reach', np.linalg.norm(g0n-sh), 'goals 1-3', [round(float(np.linalg.norm(tg['obs'][i,0,OBS_FIELDS['hist5_target_b']]-sh)),3) for i in (1,2,3)])
d_all=en
fail=np.where(d_all>0.05)[0]
print('n fail', len(fail), 'fail reach pct', np.round(np.percentile(r[fail],[10,50,90]),2), 'fail goal xyz median', np.round(np.median(Gn[fail],0),2), 'all median', np.round(np.median(Gn,0),2))
# goal-0 error by err-axis gain
def edit_err_axis(gx,gy,gz,W):
    W={k:v.copy() for k,v in W.items()}
    for h_ in range(6):
        c=cols_of('err',[h_])
        W['W0'][:,c[0]]*=gx; W['W0'][:,c[1]]*=gy; W['W0'][:,c[2]]*=gz
    return W
for g in [(1,1,1),(1.5,1,1),(1,1.5,1),(1,1,1.5),(1.5,1.5,1.5)]:
    o=simulate_tr(edit_err_axis(*g,Dw), noise=0.0, init=init_tg, idx=np.arange(4))
    tipf=fk_batch(np.c_[o['Q'][w].mean(0),np.zeros(4)]); e4=init_tg['tgt'][:4]-tipf
    print(g, 'four goals |err|', np.round(np.linalg.norm(e4,axis=1),3), 'goal0 err', np.round(e4[0],3))
```
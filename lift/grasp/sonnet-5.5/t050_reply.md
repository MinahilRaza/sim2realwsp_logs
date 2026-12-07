HYPOTHESIS: there is no generic arm or gripper dynamics shift. The matched pairs track each other to about 3e-5σ until a contact event (finger-cube contact, or the hand touching the cube during descent), where joint_acc jumps by about 1σ. That points to different contact physics in the target (cube or finger friction, mass or stiffness). The policy's closing decision is brittle to those contact transients, which gives early or high grasps.

Before I decide what to edit, I'll test this with the closing geometry. For each episode in train (100) and target (20) I'll compute the step when the fingers first start closing and the g2c vector at that moment, and then the lift success as a function of the closing height. I'll also separate train failures from target failures. If the target closes systematically higher, or if closing height predicts failure, that is the lever.

```python
def close_info(O, A):
    res=[]
    for e in range(O.shape[0]):
        fs = O[e,:,56]-O[e,:,57]   # finger sum (m)
        idx = np.where(fs < 0.075)[0]
        idx = idx[idx>20]
        if len(idx)==0: res.append((e,-1,np.nan,np.nan,np.nan,np.nan)); continue
        t = idx[0]
        res.append((e,int(t),*(O[e,t,7:10]*100), fs[t]*1000))
    return pd.DataFrame(res, columns=['ep','t_close','gx','gy','gz','fs'])
ci_tr = close_info(tr['obs'], tr['actions']); ci_tg = close_info(tg['obs'], tg['actions'])
ci_tr['succ']=tr['success']; ci_tg['succ']=tg['success']
ci_tr['first_lift'] = [int(np.argmax(tr['is_success'][e])) if tr['is_success'][e].any() else -1 for e in range(100)]
ci_tg['first_lift'] = [int(np.argmax(tg['is_success'][e])) if tg['is_success'][e].any() else -1 for e in range(20)]
ci_tr['delay']=ci_tr.first_lift-ci_tr.t_close
ci_tg['delay']=ci_tg.first_lift-ci_tg.t_close
print('TRAIN gz at close: mean %.2f std %.2f ; TARGET: mean %.2f std %.2f'%(ci_tr.gz.mean(),ci_tr.gz.std(),ci_tg.gz.mean(),ci_tg.gz.std()))
print('t_close train mean %.1f tg %.1f'%(ci_tr.t_close.mean(), ci_tg.t_close.mean()))
print('train: gz at close by outcome (first_lift within 25 steps of close = clean grasp)')
ci_tr['clean'] = (ci_tr.delay>=0)&(ci_tr.delay<=25)
ci_tg['clean'] = (ci_tg.delay>=0)&(ci_tg.delay<=25)
print(ci_tr.groupby('clean')[['gx','gy','gz','fs','t_close']].agg(['mean','std','count']).round(2))
print(ci_tg.groupby('clean')[['gx','gy','gz','fs','t_close']].agg(['mean','std','count']).round(2))
print('clean rate train', ci_tr.clean.mean(), 'target', ci_tg.clean.mean(), ' matched train', ci_tr.clean[:20].mean())
print(ci_tg.round(1).to_string())
```
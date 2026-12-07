HYPOTHESIS: The target carton is about 3.8 cm shorter, so the policy's height-blind anticipatory close lands in the gable zone. Gripper chatter that narrows the finger gap next to the shorter carton adds bump-triggered early closes. The gate holds the fingers fully open until 2 cm below the top, which addresses both.

This check found a real closed-loop side effect. With the fingers held steady and fully open, the arm's intended approach motion differs from the recorded one by 12.5 mm rms in training and 23.7 mm rms in target, against 35 mm rms intended motion overall. In the target it is on average 4.6 mm more upward. Much of this is the network's sensitivity to finger velocity, its contact sense, which reacts to the chatter. A steady-open approach is a normal training state (68% of training approach states have fw ≥ 0.075), so the question is whether approaches without chatter work as well. I will split training episodes by how much the fingers chattered during the high approach (fraction of approach states with fw < 0.075) and compare success rate and grasp timing. I will also run a sanity check: in recorded states where the fingers were already steady and open, forcing open should change the intent by about zero. If low-chatter training episodes succeed at least as often, the side effect is benign.

```python
ch_frac=[]; t_grasp=[]
for e in range(100):
    m_ = Mtr[0].reshape(100,500)[e] & (S_all[:ntr_].reshape(100,500)[e]>0.02)
    fwe = fw_all[:ntr_].reshape(100,500)[e]
    ch_frac.append(np.mean(fwe[m_]<0.075) if m_.any() else np.nan)
    t_grasp.append(tr['phase_first_step'][e,1])
dch = pd.DataFrame({'chatter':ch_frac,'succ':trs,'tg':t_grasp})
dch['bin']=pd.qcut(dch.chatter.rank(method='first'),4,labels=['q1 low','q2','q3','q4 high'])
print(dch.groupby('bin',observed=True).agg(chatter_mean=('chatter','mean'),n=('succ','size'),succ=('succ','mean'),t_grasp_med=('tg','median')).round(2).to_string())
# sanity: states already steady open
steady = (fw_rec>0.077)&(np.abs(Xa_[:,O['gripper_qvel']]).max(1)<0.005)
print('steady-open recorded states', steady.sum(), ' rms intended dp diff (mm)', np.sqrt((ddp_[steady]**2).sum(1).mean()).round(2), ' vs chattering states', np.sqrt((ddp_[~steady]**2).sum(1).mean()).round(2))
```
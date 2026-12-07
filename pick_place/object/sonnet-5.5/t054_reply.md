HYPOTHESIS: The target carton is about 3.8 cm shorter, so the policy's height-blind anticipatory close lands in the gable zone. A gripper gate referenced to the carton top, active only while the carton is in the start bin, fixes the cause.

The 346 training closes that survived G2 are harmless. They come from two training episodes (21 and 43) in which the carton had already been pushed into y > 0 without a registered grasp.

The repurposed units are reasonable choices:
- Layer-0 units 88 and 222 rank in the lowest-importance group for arm output in the pre-grasp and held phases (0.076 and 0.063, against a median of 0.104).
- Layer-1 unit 82 is below the median (0.074 against 0.149) and has essentially no gripper role. The lowest-importance layer-1 units do affect the gripper.

The open question is whether the gate could create a loop: hold open, the policy rises, comes back, closes, is blocked again. With the fingers held open in overridden states, 72% still intend to descend (median −3.6 mm), but the 90th percentile is +38 mm (upward). I will break the fingers-open intended dz down by s bin and by environment. If the hand keeps descending near and below the threshold, the gate leads to a lower clamp. If it rises there, the threshold is a trap.

```python
s_over = S_all[over]; env_over = np.where(np.concatenate([np.zeros(ntr_,bool),np.ones(10000,bool)])[over],'tg','tr')
bins_ = [-0.03,-0.02,-0.01,0.0,0.01,0.02,0.04,0.2]
dfo = pd.DataFrame({'s':s_over,'env':env_over,'dz_open':dz_open,'dz_rec':dz_rec,'up':dz_open>5})
dfo['sbin']=pd.cut(dfo.s,bins_)
print(dfo.groupby(['env','sbin'],observed=True).agg(n=('s','size'),dz_open_med=('dz_open','median'),dz_rec_med=('dz_rec','median'),frac_up=('up','mean')).round(2).to_string())
# which (episode, step) have strong upward intent with open fingers?
idx_over = np.where(over)[0]
up_i = idx_over[dz_open>20]
print('strong-up states:', len(up_i), 'train eps', np.unique(up_i[up_i<ntr_]//500)[:20], 'target eps', np.unique((up_i[up_i>=ntr_]-ntr_)//500))
```
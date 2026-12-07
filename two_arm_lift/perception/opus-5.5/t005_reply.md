HYPOTHESIS: The pot-position sensor in the target is biased by +1.0 cm in world x and carries about 3 mm of white noise per axis per step. This applies to pot_pos, handle0/1_xpos and gripper_to_handle0/1 together. The policy steers the grippers by these vectors, so it aims about 1 cm off laterally and its fine positioning jitters, which costs grasps (robot0 especially) and destabilises holding.

The rest-phase analysis is very clean. Across all 20 episodes the observed minus true pot position has mean (+0.0098, -0.0003, -0.0001) m. The spread of the episode means (0.8 mm) is exactly what 12 samples of 2.7 mm white noise predict, so the bias is a constant, not a per-episode random offset. The noise is common to all five pot-derived fields (consistency error 0), and the quaternion is noise-free. I still need to rule out that the pot is physically displaced. I will compare gripper_to_handle while both handles are held: with a sensor bias, the target values should equal the training ones plus (+0.01, 0, 0) for both robots. I will also check the observed pot z at the moment success switches on, which tests the absence of a z bias. If the held-phase offset is about +1 cm in x for both arms, the sensor-bias explanation is confirmed.

```python
def held_stats(D, eps_idx):
    g0=[];g1=[]
    for e in eps_idx:
        ph = D['phases'][e]
        m = ph[:,2] & ph[:,3] & ph[:,4]
        m = np.r_[False, m[:-1]]  # phases are after step; obs before next step
        if m.sum()>20:
            g0.append(D['obs'][e][m,13:16].mean(0)); g1.append(D['obs'][e][m,16:19].mean(0))
    return np.array(g0), np.array(g1)
g0r,g1r = held_stats(tr, range(100)); g0t,g1t = held_stats(tg, range(20))
print('train held g0_to_h0 mean', g0r.mean(0).round(4), 'sd', g0r.std(0).round(4), 'n', len(g0r))
print('targ  held g0_to_h0 mean', g0t.mean(0).round(4), 'sd', g0t.std(0).round(4), 'n', len(g0t))
print('train held g1_to_h1 mean', g1r.mean(0).round(4), 'sd', g1r.std(0).round(4))
print('targ  held g1_to_h1 mean', g1t.mean(0).round(4), 'sd', g1t.std(0).round(4))
# success switch: observed pot z at first success step
for D,nm in [(tr,'train'),(tg,'target')]:
    zs=[]
    for e in range(len(D['seed'])):
        fs = D['phase_first_step'][e,5]
        if fs>0: zs.append(D['obs'][e, fs+1, 2] if fs+1<500 else np.nan)
    print(nm,'obs pot z right after success first true', np.nanmean(zs).round(4), np.nanstd(zs).round(4))
# noise during holding: high-freq diff of pot pos vs eef midpoint
for D,nm in [(tr,'train'),(tg,'target')]:
    res=[]
    for e in range(len(D['seed'])):
        ph=D['phases'][e]; m=np.r_[False,(ph[:,2]&ph[:,3]&ph[:,4])[:-1]]
        if m.sum()>50:
            mid=(D['obs'][e][:,54:57]+D['obs'][e][:,104:107])/2
            r=(D['obs'][e][:,0:3]-mid)[m]
            res.append(r.std(0))
    print(nm,'std of (pot_pos - eef midpoint) while held', np.mean(res,0).round(4))
```
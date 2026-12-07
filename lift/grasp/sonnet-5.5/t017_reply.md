HYPOTHESIS: the cube sits off-centre along the pad width (g2c x about -1.5 cm), so gravity twists it about the pinch axis and it creeps out of the grasp; a heavier target cube speeds this up, causing drops and regrasp cycles that sometimes end in failure.

Episode 0 shows it clearly. In training the gap closes slowly over 400 steps while the cube slides out along x (g2c x from -0.012 to -0.030) but is still held at the end. In the target the cube drops at step 145 and the policy keeps regrasping and dropping in cycles. I'll test it quantitatively over all 100 training and 20 target episodes: count drop events (lifted to not lifted), measure the grasp offset g2c x, y, z at first lift, and relate both to drops and to final failure.

```python
def episode_table(d, E):
    rows=[]
    for e in range(E):
        s = d['is_success'][e].astype(int)
        drops = int(((s[:-1]==1)&(s[1:]==0)).sum())
        frac = s.mean()
        if s.any():
            tl = int(np.argmax(s)); o = d['obs'][e,tl]
            g = o[7:10]
        else:
            tl=-1; g=np.array([np.nan]*3)
        # cube rest height (size)
        half = d['obs'][e,60,2]-0.8
        rows.append(dict(ep=e, succ=int(d['success'][e]), drops=drops, frac=frac, tl=tl, gx=g[0], gy=g[1], gz=g[2], half=half))
    return pd.DataFrame(rows)
T_tr = episode_table(tr,100); T_tg = episode_table(tg,20)
print('train: drops dist', T_tr.drops.value_counts().sort_index().to_dict(), ' target:', T_tg.drops.value_counts().sort_index().to_dict())
print('train frac of eps with >=1 drop: %.2f ; target %.2f'%((T_tr.drops>0).mean(), (T_tg.drops>0).mean()))
print('matched 20: train drops', T_tr.drops[:20].values, ' target', T_tg.drops.values)
print(T_tr.groupby('drops')[['succ','gx','gy','gz','half','tl']].mean().round(4))
print('corr gx with drops:', np.corrcoef(T_tr.gx.fillna(T_tr.gx.mean()), T_tr.drops)[0,1].round(3), ' |gx|:', np.corrcoef(np.abs(T_tr.gx.fillna(0)), T_tr.drops)[0,1].round(3))
print('gx quantiles train', np.nanpercentile(T_tr.gx,[5,25,50,75,95]).round(4), ' gy', np.nanpercentile(T_tr.gy,[5,25,50,75,95]).round(4), ' gz', np.nanpercentile(T_tr.gz,[5,25,50,75,95]).round(4))
print('success rate by |gx|>0.015:', T_tr.groupby(np.abs(T_tr.gx)>0.015)['succ'].agg(['mean','count']).to_dict())
print(T_tg[['ep','succ','drops','frac','tl','gx','gy','gz']].round(3).to_string())
```
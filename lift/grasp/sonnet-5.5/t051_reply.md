HYPOTHESIS: closing starts when the eef is still about 1–2.5 cm above the cube centre, and the policy relies on continuing to descend 1–3 cm while the fingers close. In the target the contact between pads and cube blocks that descent (ep 6 stalls at gz = −1.1 cm and never lifts). The grasp then stays high or off-centre, and the policy, which wants to go lower, never starts a proper lift.

A direct check is to compare the post-closure descent profile gz(t_close + k) for train and target episodes, and the finger-sum profile. If the target stalls (smaller final gz) even in clean episodes, this is systematic. I'll also compare gz at the moment of first lift.

```python
def aligned(O, ci, key, K=26):
    out=[]
    for _,r in ci.iterrows():
        t=int(r.t_close)
        if t<0 or t+K>=500: continue
        out.append(O[int(r.ep), t:t+K, key])
    return np.array(out)
gz_tr = aligned(tr['obs'], ci_tr, 9)*100; gz_tg = aligned(tg['obs'], ci_tg, 9)*100
fs_tr = (aligned(tr['obs'], ci_tr, 56)-aligned(tr['obs'], ci_tr, 57))*1000
fs_tg = (aligned(tg['obs'], ci_tg, 56)-aligned(tg['obs'], ci_tg, 57))*1000
ez_tr = aligned(tr['obs'], ci_tr, 47)*100; ez_tg = aligned(tg['obs'], ci_tg, 47)*100
ks=[0,2,4,6,8,10,12,14,16,20,25]
print('k          ', ks)
print('gz train   ', gz_tr.mean(0)[ks].round(2)); print('gz target  ', gz_tg.mean(0)[ks].round(2))
mt = ci_tr.index<20
print('gz train m ', gz_tr[:20].mean(0)[ks].round(2))
print('gz tg clean', gz_tg[ci_tg.clean.values].mean(0)[ks].round(2))
print('gz tg bad  ', gz_tg[~ci_tg.clean.values].mean(0)[ks].round(2))
print('gz tr bad  ', gz_tr[~ci_tr.clean.values].mean(0)[ks].round(2), ' n', (~ci_tr.clean.values).sum())
print('fs train   ', fs_tr.mean(0)[ks].round(1)); print('fs target  ', fs_tg.mean(0)[ks].round(1))
print('fs tg bad  ', fs_tg[~ci_tg.clean.values].mean(0)[ks].round(1)); print('fs tr bad  ', fs_tr[~ci_tr.clean.values].mean(0)[ks].round(1))
print('train bad eps:', ci_tr[~ci_tr.clean][['ep','t_close','gx','gy','gz','succ','first_lift']].round(1).to_string())
# gz at first lift
print('gz at first lift: train', np.nanmean([tr['obs'][e,r,9]*100 for e,r in enumerate(ci_tr.first_lift) if r>0]).round(2), ' target', np.nanmean([tg['obs'][e,r,9]*100 for e,r in enumerate(ci_tg.first_lift) if r>0]).round(2))
```
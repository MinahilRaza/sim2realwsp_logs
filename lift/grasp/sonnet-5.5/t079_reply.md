HYPOTHESIS: a tilted cube pinned in the grasp keeps the policy in a no-lift fixed point because its cube_quat inputs are out of distribution. The evidence is that in ep 16 swapping only the cube_quat group (or g2c or cube_xy) turns the arm action from push-down (cos −0.58) to lift-like (cos +0.37, |arm| 0.36 → 0.75). Ep 6 (no tilt) is diffuse, with no single group responsible.

Now I'll test the tilt attenuation more directly, on all the "cube pinched and tilted but not lifted" states in train and target (tilt > 12°, cube z < 0.84, fingers closed on something, 30 < fs < 65). For attenuation scales 1, 0.5, 0.25 and 0 on W0[:, 3:5] I'll measure the arm-action cosine to the typical lift, |arm|, and a7 sign, and I'll count how many episodes these states cover, to judge whether the effect is a pattern or a one-off.

```python
def pinched_tilted(O, name):
    tl_ = np.vectorize(lambda *a: 0)  # placeholder
    q = O[...,3:7]; tlt = tilt_deg(q)
    fs = (O[...,56]-O[...,57])*1000
    m = (tlt>12)&(O[...,2]<0.84)&(fs>30)&(fs<65)
    return m
mt_tr = pinched_tilted(TR_O,'tr'); mt_tg = pinched_tilted(TG_O,'tg')
print('pinched-tilted states: train', mt_tr.sum(), 'in', mt_tr.any(1).sum(), 'eps (final success of those eps %.2f)'%TR_S[mt_tr.any(1)].mean(), '; target', mt_tg.sum(), 'in', mt_tg.any(1).sum(), 'eps, success', TG_S[mt_tg.any(1)].mean() if mt_tg.any() else None)
print('train eps:', np.where(mt_tr.any(1))[0].tolist(), ' target eps:', np.where(mt_tg.any(1))[0].tolist())
Xp = np.concatenate([normalize(TR_O[mt_tr]), normalize(TG_O[mt_tg])]); print('n states', len(Xp))
ep_ids = np.r_[np.where(mt_tr)[0], 1000+np.where(mt_tg)[0]]
for sc in [1.0,0.5,0.25,0.0]:
    a = act_with_W0cols(Xp,[3,4],sc)
    cos_ = np.array([cosf(a[i,:7],mean_lift) for i in range(len(a))])
    print(f'scale {sc}: mean cos-to-lift {cos_.mean():+.2f}  frac cos>0.3 {np.mean(cos_>0.3):.2f}  mean|arm| {np.linalg.norm(a[:,:7],axis=1).mean():.2f}  a7>0 frac {np.mean(a[:,7]>0):.2f}')
# per-episode summary at scale 1 vs 0.25 (cos)
a1 = act_with_W0cols(Xp,[3,4],1.0); a2 = act_with_W0cols(Xp,[3,4],0.25)
c1 = np.array([cosf(a1[i,:7],mean_lift) for i in range(len(a1))]); c2=np.array([cosf(a2[i,:7],mean_lift) for i in range(len(a2))])
df_p = pd.DataFrame({'ep':ep_ids,'c1':c1,'c025':c2}); print(df_p.groupby('ep').mean().round(2).T.to_string())
```
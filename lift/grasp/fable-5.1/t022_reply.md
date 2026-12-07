HYPOTHESIS: after the cube is lost it often lands on a different face, so its quaternion leaves the training distribution (training cubes are only yawed about z); the fixed normalisation then blows those inputs up to the clip limit, saturating the network into a near-zero, static action (deadlock); the target's stiff, non-impaling contact makes cube loss and tumbling far more frequent than in training.

The decisive clue is the ep84 hover state: cube_quat = (0.24, 0.665, 0.665, 0.24), i.e. the cube is lying on a side face, versus the training distribution (0, 0, sin, cos); replacing only cube_quat by an in-distribution value changes the action from ≈0 to a large one, while replacing joint/eef fields barely matters. I will now verify this mechanism quantitatively: print the normalisation mean/std for cube_quat, compute the normalised cube_quat inputs in all deadlock states (training failures and target ep15/16/18/6) and in normal states, count how many inputs sit at the clip limit, and check how saturated the hidden layers are (fraction |h| > 0.99) in deadlock versus normal states.

```python
print('NORM keys', list(NORM.keys()) if isinstance(NORM,dict) else type(NORM))
mean = NORM['obs_mean'] if isinstance(NORM,dict) else None; var = NORM['obs_var']; print('eps', NORM.get('epsilon'), 'clip', NORM.get('clip_obs'))
sd = np.sqrt(var+NORM.get('epsilon',1e-8))
print('cube_quat mean', mean[3:7].round(4), 'std', sd[3:7].round(4))
print('cube_pos  mean', mean[0:3].round(4), 'std', sd[0:3].round(4))
print('eef_quat mean', mean[48:52].round(3),'std', sd[48:52].round(3))
def satstats(obs):
    x,pre0,h0,pre1,h1,out = policy_forward(W, np.atleast_2d(obs))
    return (np.abs(x)>=NORM['clip_obs']-1e-6).sum(1), (np.abs(h0)>0.99).mean(1), (np.abs(h1)>0.99).mean(1), x
states = {'tr ep84 hover':otr[84,499],'tr ep57 closed':otr[57,499],'tr ep65':otr[65,499],'tr ep89':otr[89,499],'tr ep22':otr[22,499],'tr ep86':otr[86,499],
          'tg ep15':otg[15,300],'tg ep16':otg[16,250],'tg ep18':otg[18,250],'tg ep6':otg[6,250],'tr ep0 approach t=60':otr[0,60],'tr ep0 hold t=200':otr[0,200]}
for k,o in states.items():
    nclip,s0,s1,x = satstats(o)
    print(f'{k:22s} cube_quat={o[3:7].round(3)} xquat={x[0,3:7].round(1)} n_clipped={nclip[0]} sat_h0={s0[0]:.2f} sat_h1={s1[0]:.2f} a={act(o)[0].round(2)}')
```
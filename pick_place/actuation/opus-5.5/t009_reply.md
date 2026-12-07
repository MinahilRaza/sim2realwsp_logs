HYPOTHESIS: A constant 2-step (100 ms) action delay in the target environment destabilises the policy's high-gain, mostly saturated (relay-like) feedback loops, producing joint and gripper limit cycles with a period of about 8 steps that prevent precise grasping and holding.

The policy reproduces the recorded actions exactly in both environments (max error 3e-8), so counterfactual forward passes on the recorded observations are reliable. The joint outputs are strongly saturated before clipping. Joints 0, 2, 4 and 6 have |pre-clip| > 1 in 61-91% of steps, with 90th percentiles of 2.1-6.7, and joint 6 is basically bang-bang. Just scaling the output rows down would therefore leave much of the relay behaviour in place, and it suggests the loop gain sits at the hidden layers. Before designing a fix I want to see how the target failures actually unfold, so I know which loop matters. I'll measure the size of the fast joint oscillation as the residual of q around a 9-step moving average, converted to an eef-position wobble, in the approach window of each environment. For each failed target episode I'll also summarise how the eef-to-carton distance, finger opening, grasp flag and carton height evolve. If the target shows several times larger wobble and failures where the gripper closes while the hand is still moving or misplaced, that confirms that the oscillation is the failure mechanism.

```python
from scipy.ndimage import uniform_filter1d
def wobble(obs, sl):
    q = obs[:, :, jp]; e = obs[:,:,OBS_FIELDS['eef_pos']]
    qr = q - uniform_filter1d(q, 9, axis=1); er = e - uniform_filter1d(e, 9, axis=1)
    return np.abs(qr[:, sl]).mean((0,1)), np.linalg.norm(er[:, sl],axis=-1).mean()
for name, sl in [('10-60',slice(10,60)),('60-200',slice(60,200)),('200-490',slice(200,490))]:
    wq, we = wobble(obs_tr[:20], sl); wq2, we2 = wobble(obs_tg, sl)
    print(name,'train q-wobble', wq.round(4), 'eef mm', round(we*1000,2), '| target', wq2.round(4), 'eef mm', round(we2*1000,2))
def summarize(obs, ph, e, step=10, T=300):
    d = np.linalg.norm(obs[e,:,7:10]-obs[e,:,49:52],axis=-1)
    g = obs[e,:,60]-obs[e,:,61]
    z = obs[e,:,9]
    rows=[]
    for t in range(0,T,step):
        rows.append(f"{t}:d{d[t]*100:.0f} g{g[t]*1000:.0f} z{(z[t]-z[0])*100:.0f} G{int(ph[e,t,1])}")
    return ' '.join(rows)
for e in [1,2,9,10,13,16,18]:
    print('TG', e, summarize(obs_tg, ph_tg, e))
    print('TR', e, summarize(obs_tr, ph_tr, e, T=200))
```
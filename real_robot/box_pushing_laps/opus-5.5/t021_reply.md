HYPOTHESIS: Besides the ±0.15 velocity clip and latency, the real robot keeps its body level: projected gravity ≈ (0.00, 0.00, -1.00), while in training the base pitches nose-up about 5° and rolls about 2° (median (-0.092, -0.031, -0.995)). The sh1 shoulder also sits about 0.12 rad lower. These shifts put the policy's proprioceptive inputs out of distribution and may drive its wrong reach/contact behaviour.

Projected gravity in the target is tightly level (10-90%: x -0.002…0.010), while training never is (x -0.117…-0.061, y -0.07…+0.006). The body-pose commands are all zero on the robot. So both an input shift (projected_gravity, arm_q_rel sh1) and a geometric shift (arm reach) exist. Next I'll test causally whether these input shifts change the policy's actions. On target observations I'll replace projected_gravity with the training median, and separately shift sh1 arm_q_rel by +0.12. On training observations I'll do the reverse (level gravity, sh1 -0.12). I'll measure the change in clipped actions per channel, at several strengths. Large action changes from a 0.09 gravity shift would make the level body a primary cause through the input pathway. Small changes would leave the actuation differences as the main story.

```python
W = {n: load_original(n) for n in NAMES}
def act(W, obs): return np.clip(policy_forward(W, obs)[-1], -1, 1)
rng=np.random.default_rng(0)
tg_obs=np.concatenate([G['obs'][k,:len(P[k])] for k in range(16)]); tr_obs=np.concatenate([T['obs'][e,:int(T['length'][e])] for e in range(100)])
tg_s=tg_obs[rng.choice(len(tg_obs),20000,replace=False)]; tr_s=tr_obs[rng.choice(len(tr_obs),20000,replace=False)]
base_tg=act(W,tg_s); base_tr=act(W,tr_s)
pg_med_tr=np.median(pg_tr,0)
def cf(obs, f):
    o=obs.copy(); f(o); return o
for alpha in [0.5,1.0]:
    o=cf(tg_s, lambda o: o.__setitem__((slice(None),slice(6,9)), o[:,6:9]+alpha*(pg_med_tr-np.array([0,0,-1.]))))
    d=act(W,o)-base_tg; print('target, pg->train*%.1f'%alpha, 'mean|da|',np.round(np.abs(d).mean(0),3), 'mean da',np.round(d.mean(0),3))
    o=cf(tr_s, lambda o: o.__setitem__((slice(None),slice(6,9)), o[:,6:9]-alpha*(pg_med_tr-np.array([0,0,-1.]))))
    d=act(W,o)-base_tr; print('train, pg->level*%.1f'%alpha, 'mean|da|',np.round(np.abs(d).mean(0),3), 'mean da',np.round(d.mean(0),3))
for dsh in [0.12]:
    o=cf(tg_s, lambda o: o.__setitem__((slice(None),10), o[:,10]+dsh)); d=act(W,o)-base_tg; print('target sh1+%.2f'%dsh,np.round(np.abs(d).mean(0),3),np.round(d.mean(0),3))
    o=cf(tr_s, lambda o: o.__setitem__((slice(None),10), o[:,10]-dsh)); d=act(W,o)-base_tr; print('train sh1-%.2f'%dsh,np.round(np.abs(d).mean(0),3),np.round(d.mean(0),3))
```
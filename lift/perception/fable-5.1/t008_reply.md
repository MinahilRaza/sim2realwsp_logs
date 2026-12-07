HYPOTHESIS: the target environment corrupts only the cube-position sensor (+1 cm x-bias, 3 mm white noise); the policy centres the gripper on the biased reading and grasps the cube ~1 cm further off-centre than in training, so with the policy's inherently oscillating arm commands the marginal grasp slips.

The drop sequences show the arm joint commands alternating ±1 step to step (a limit-cycle shake present in training too), the gripper command fluctuating around +0.5, and then the fingers closing from their holding width to fully closed within 3–4 steps — the cube slips out, it is not released. The holding finger width differs widely between episodes (0.006–0.008 vs 0.021), so the grasp geometry varies. I will now compare, for matched episodes, the observed and (bias-corrected) true gripper-to-cube offset and the finger width during the hold in training vs target, to see whether target grasps are systematically more off-centre (true x offset larger by ~1 cm) and held with less finger engagement; that would make the bias the main cause and the noise secondary.

```python
rows=[]
for e in range(20):
    for name,O,A,S in [('tr',obs_tr,act_tr,tr['is_success']),('tg',obs_tg,act_tg,tg['is_success'])]:
        lifted = np.where(S[e])[0]
        if len(lifted)==0: rows.append((e,name,None)); continue
        t0 = lifted[0]+10; t1 = min(lifted[0]+60, lifted[-1])
        g = O[e,t0:t1,7:10].mean(axis=0); f = O[e,t0:t1,56].mean()
        rows.append((e,name,g.round(4),round(f,4), len(lifted)))
for i in range(0,len(rows),2):
    print(rows[i], '||', rows[i+1])
print('finger qpos at step 0 (open):', obs_tr[0,0,56:58], ' when fully closed after drop:', obs_tg[0,420,56:58])
print('cube quat vs eef quat ep0 train t=150:', obs_tr[0,150,3:7], obs_tr[0,150,48:52])
```
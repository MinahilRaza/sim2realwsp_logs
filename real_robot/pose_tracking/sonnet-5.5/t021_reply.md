HYPOTHESIS: The real arm's extra lag turns the policy's velocity feedback (arm_qd, tip_vel) from damping into excitation at about 4 Hz, which causes the sustained oscillation.

The surrogate stopped only because a variable holding the real-arm fit was overwritten by the later training-arm fit. I will set the real-arm parameters explicitly to the fitted values (dead time 17.6 ms, lag 7.4 ms, duration factor 0.978) and rerun the same validation. The test is unchanged: the training surrogate should succeed about as often as recorded, and the target surrogate should fail with an oscillation like the logged one.

```python
REAL = (0.01761545, 0.00743306, 0.97767093)
sol = type('S',(),{})(); sol.x = np.array(REAL)
t0=time.time()
otr = simulate(W0orig,'tr',init_tr,T=400,noise=1.0)
print('train surrogate success', score(otr,'tr',0.02).sum(), 'recorded', tr['success'].sum(), 'agreement', (score(otr,'tr',0.02)==tr['success']).mean(), time.time()-t0)
otg = simulate(W0orig,'tg',init_tg,T=int(round(8/0.0219))+1,noise=0.0)
print('target surrogate success', score(otg,'tg',0.0219).sum(), 'of 20')
for i in range(8):
    nrec = min(tg['length'][i], 365)
    d,v,e = dist_speed(tg,i)
    print(i, tg['goal_id'][i], 'rec late d %.3f v %.3f qd std'%(d[nrec-80:nrec].mean(), v[nrec-80:nrec].mean()), np.round(tg['obs'][i,nrec-80:nrec][:,OBS_FIELDS['hist5_arm_qd']].std(0)[:6],2), '\n     sim late d %.3f v %.3f qd std'%(otg['D'][-80:,i].mean(), otg['S'][-80:,i].mean()), np.round((np.diff(otg['Q'][-81:,:,:][:,i],axis=0)/0.0219).std(0),2))
for i in range(4): print('train goal', i, 'sim late d', np.round(otr['D'][-50:,i].mean(),3), 'rec', np.round(np.linalg.norm(tr['obs'][i,350:400][:,OBS_FIELDS['hist5_err5']]/5,axis=1).mean(),3), 'sim v', np.round(otr['S'][-50:,i].mean(),3))
d_rec = np.array([np.linalg.norm(tr['obs'][i,350:400][:,OBS_FIELDS['hist5_err5']]/5,axis=1).mean() for i in range(100)])
d_sim = otr['D'][350:400].mean(0)
print('late dist: corr', np.corrcoef(d_rec,d_sim)[0,1], 'mean abs diff', np.abs(d_rec-d_sim).mean(), d_rec.mean(), d_sim.mean())
```
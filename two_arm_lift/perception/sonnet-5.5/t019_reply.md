HYPOTHESIS: the pot-position sensor bias (+9.8 mm world x) is the dominant pathway. Before contact its effect on robot0's commands is about 10 times the noise effect (accumulated joint-target displacement over steps 0 to 14: bias 0.072 rad vs noise 0.007 rad; robot1 0.097 vs 0.012). The bias systematically steers the approach, and the white noise matters much less.

This separates the two components clearly: the bias, not the noise, drives the systematic command changes, consistently in direction (robot0 joints 0 and 2 about −0.04 rad each over 15 steps). However, the observed joint divergence by step 15 was only about 0.005 rad max. Either the joint 0 and joint 2 changes largely cancel in Cartesian space (both rotate roughly about vertical axes in the home pose, so a yaw-like redistribution), or the closed loop compensates. I will compare the accumulated commanded differences Σ0.05(a_tg − a_tr) per joint with the actual joint-position differences at step 15. I will also compute the actual eef displacement difference. That shows how the bias materialises physically: a hand position shift, or a change in arm configuration (null-space or wrist), which would affect grasp orientation.

```python
for k in [18,19,5,7,0,3]:
    s=seeds[k]
    cmd = 0.05*(tg['actions'][k,:15,0:7]-tr['actions'][s,:15,0:7]).sum(0)
    act = f(O_tg[k,15],'robot0_joint_pos')-f(O_tr[s,15],'robot0_joint_pos')
    de = (f(O_tg[k,15],'robot0_eef_pos')-f(O_tr[s,15],'robot0_eef_pos'))*1000
    print(s,'cmd sum',np.round(cmd,3),' actual dq',np.round(act,4),' d eef mm',np.round(de,1))
print('train actions robot0 steps 0-14, ep seeds 37 mean:', np.round(tr['actions'][37,:15,0:8].mean(0),2))
print('frac saturated |a|>=0.999 robot0 dims in steps 0-14 (train):', np.round((np.abs(tr['actions'][:,:15,0:8])>=0.999).mean((0,1)),2))
```
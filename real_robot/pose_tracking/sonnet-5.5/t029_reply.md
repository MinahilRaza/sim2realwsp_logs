HYPOTHESIS: The real arm's extra lag turns the policy's velocity feedback (arm_qd, tip_vel) from damping into excitation at about 4 Hz, which causes the sustained oscillation.

With per-joint dynamics the surrogate now fails all 20 target rollouts, rings at 4.2-4.5 Hz like the robot, and matches goals 2 and 3 fairly well on distance and ripple. On goals 0 and 1 it still rings much harder than the robot, and goal 0 is nearly quiet in reality. I will look at the late goal-0 record directly (sent commands against joint motion), and drive the surrogate arm open-loop on it, to see whether the real joints ignore small commands, for instance through friction or a deadband. That decides whether a larger play term is justified by data.

```python
i=0
x=tlogs[i]; n=len(x['q'])
o,ov = sim_tg_openloop(i, T=n)
def arm_open_full(i):
    global params_idx
    params_idx=list(range(6))
    return arm_open(tlogs[i], (PJ[:,0],PJ[:,1],PJ[:,2],PJ[:,3]))
pos,vel = arm_open_full(i)
for k0 in (300,600,800):
    sl=slice(k0,k0+100)
    print('k0',k0)
    for name,arr in [('sent',x['sent']),('real q',x['q']),('sim q (open loop)',pos),('filt',x['filt'])]:
        print(f'  {name:18s} std', np.round(arr[sl].std(0),4), 'p2p', np.round(np.ptp(arr[sl],axis=0),4))
    print('  qd real std', np.round(x['qd'][sl].std(0),3), 'sim', np.round(vel[sl].std(0),3))
    print('  mean sent - q', np.round((x['sent'][sl]-x['q'][sl]).mean(0),4))
print(np.round(x['q'][600:640:2,[1,2,3,4]],4).T)
print(np.round(x['sent'][600:640:2,[1,2,3,4]],4).T)
```
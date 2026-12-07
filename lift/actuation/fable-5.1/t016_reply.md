HYPOTHESIS: the target arm not only responds more slowly but joint 2 (and 6) drift against their commands (joint-2 velocity ≈ −0.036 rad/s during descent while the policy commands +0.37), and the policy reads that velocity pattern as the cue to close (∂a7/∂v2 ≈ −5.3 per rad/s), so it closes 1–2 cm too high.

The per-joint analysis shows the premature close votes are mostly explained by joint 2's velocity (swapping it alone flips 46% of the votes, mean a[7] 0.30 → 0.07) and secondarily joint 1/6; uniform velocity scaling does not help (it even increases a[7]), so the cause is a changed velocity *pattern*, most notably joint 2 moving negative in the target although commanded positive. I will now look at joint 2 and 6 trajectories versus their cumulative commands in both environments across the whole approach, and check whether the drift is a constant-velocity "sag" (unmodelled gravity/coupling torque against a weaker controller) or command-tracking failure. This decides whether a velocity-input edit (e.g. remove the policy's dependence on the joint-2 velocity, or offset its reading) is the right lever.

```python
i=0
for env,d in [('train',tr),('target',tg)]:
    o=d['obs'][i]; a=d['actions'][i]
    print(env)
    print(' t     :', np.arange(0,130,10))
    for j in [1,2,3,6]:
        print(' q%d    :'%j, o[0:130:10,10+j].round(3))
        print(' cum cmd%d:'%j, (o[0,10+j]+0.05*np.cumsum(a[:,j])[0:130:10]).round(3))
        print(' a%d    :'%j, a[0:130:10,j].round(2))
# across all 20 eps: mean joint vel per joint during steps 30-90 (pure descent), both envs
print('mean vel train 30-90', tr['obs'][:20,30:90,31:38].mean(axis=(0,1)).round(4))
print('mean vel target 30-110', tg['obs'][:20,30:110,31:38].mean(axis=(0,1)).round(4))
print('mean act train 30-90', tr['actions'][:20,30:90,:7].mean(axis=(0,1)).round(2))
print('mean act target 30-110', tg['actions'][:20,30:110,:7].mean(axis=(0,1)).round(2))
```
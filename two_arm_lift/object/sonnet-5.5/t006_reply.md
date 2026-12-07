HYPOTHESIS: the target pot body is bigger (about 16.8 cm instead of 14 cm; rim and handles 2.8 cm higher, handles 1.4 cm farther out). The policy's descent toward the handle lands a finger on the higher, wider pot rim or handle, where the gripper gets stuck about 2 cm above the bar and never closes. A second possibility is that the policy reads the raised pot/handle heights as "pot already lifted".

In target seed 9, robot0 follows the training trajectory almost exactly until step 15. Then its descent stops at eef z ≈ 0.978, which is about 1 cm above the new rim height (0.80 + 0.168 = 0.968). Its finger positions turn asymmetric (0.040 / -0.031) while the gripper is commanded open, so one finger is being pushed by a contact. In training the same arm keeps descending to z ≈ 0.92 and closes on the bar. Pot and handle z never vary before lift in training. The normalised inputs for pot z / handle z may therefore make the target pot look like a lifted pot.

Next:
1. Check the normalisation statistics of these fields, to get the size of the shift in normalised units.
2. Check across all target episodes whether stalled grippers sit at about the rim height with asymmetric fingers.
3. Check whether the pot gets pushed.

If stalls cluster at about 0.97-0.98 with finger asymmetry, that supports the collision mechanism. Large normalised shifts in pot z / handle z would support the misreading mechanism.

```python
mu=NORM['obs_mean'] if 'obs_mean' in NORM else None
print(NORM.keys())
mean=np.asarray(NORM['obs_mean']); var=np.asarray(NORM['obs_var']); eps=NORM['epsilon']; clip=NORM['clip_obs']
sd=np.sqrt(var+eps)
for name,i in [('pot_x',0),('pot_y',1),('pot_z',2),('h0x',7),('h0y',8),('h0z',9),('h1x',10),('h1y',11),('h1z',12),('g0x',13),('g0y',14),('g0z',15),('g1x',16),('g1y',17),('g1z',18),('eef0z',56),('eef1z',106)]:
    print(name, 'mean',round(mean[i],4),'sd',round(sd[i],4), 'target step0 norm', round((O_tg[0,0,i]-mean[i])/sd[i],2),'train step0 norm', round((O_tr[0,0,i]-mean[i])/sd[i],2))
print('clip',clip,'eps',eps)
# stall analysis: for each failing target episode, eef z median over steps 20-150, finger asym
for e,s in enumerate(seeds_tg):
    out=[int(s), int(tg['success'][e])]
    for r in (0,1):
        eef = O_tg[e,:,54:57] if r==0 else O_tg[e,:,104:107]; gq=O_tg[e,:,65:67] if r==0 else O_tg[e,:,115:117]
        out += [f'r{r} eefz[20:150] med {np.median(eef[20:150,2]):.3f} asym {np.median(gq[20:150].sum(1)):.3f}']
    pz=O_tg[e,:,2]; pp=O_tg[e,:,0:2]
    out += [f'pot xy drift {np.linalg.norm(pp[150]-pp[0]):.3f} potz max {pz.max():.3f}']
    print(*out)
```
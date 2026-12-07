HYPOTHESIS: The target cube is larger and heavier; besides the hover sag (fixed by A+B+D), the policy's lateral approach has a ~36 % proportional tracking error plus a +0.5 cm constant bias along the finger axis, because its lateral command weights the arm's own absolute displacement more than the cube's; removing the absolute-y pull makes the loop relative and leaves only the constant bias.

Per episode, V1 gives a nearly cube-independent settle offset of about +0.4–0.75 cm (the 2.9 cm "max" came from a few single-state outliers, the vy-vs-displacement curves are smooth single crossings), so the proportional error is removed and only the constant bias remains. To decide how to remove the constant (perceived cube shift in cube_y+g2c_y, possibly tied to the open-finger state), I need to know whether a ~0.5 cm perceived cube shift in the hover phase actually harms the lift command, as the linear sensitivity (−0.005/cm) suggests, or whether the recorded hover g2c_y already varies that much without effect. I will print the V1 settle quantiles, the recorded hover g2c_y distribution, and the hover vz / a7 response to cube-only y shifts of ±0.3, ±0.5, ±1 cm on train and target hover states with the base weights.

```python
f1=lambda O: act_w(V1,O); dy1=settle_dy(f1, Ol); pg1=Ol[:,8]-dy1
print('V1 settle g2c_y quantiles (cm):', np.round(np.nanpercentile(pg1,[1,5,25,50,75,95,99])*100,2))
fb=lambda O: act_w(Wbase,O); dyb=settle_dy(fb, Ol); pgb=Ol[:,8]-dyb
print('base settle g2c_y quantiles (cm):', np.round(np.nanpercentile(pgb,[1,5,25,50,75,95,99])*100,2))
for lab,Oh in [('train',O_hover_tr),('target',O_hover_tg)]:
    print(lab, 'hover recorded g2c_y: mean %.4f sd %.4f  p5 %.4f p95 %.4f | g2c_x mean %.4f sd %.4f' % (Oh[:,8].mean(), Oh[:,8].std(), np.percentile(Oh[:,8],5), np.percentile(Oh[:,8],95), Oh[:,7].mean(), Oh[:,7].std()))
    ab = act_w(Wbase,Oh); vb = vz(ab).mean()
    row=[]
    for d in [-0.01,-0.005,-0.003,0.003,0.005,0.01]:
        O2=Oh.copy(); O2[:,1]+=d; O2[:,8]+=d; a2=act_w(Wbase,O2)
        row.append('%+.1fcm: vz %.5f rel %.2f' % (d*100, vz(a2).mean(), (a2[:,7]<0).mean()))
    print('   base vz %.5f rel %.2f ||' % (vb, (ab[:,7]<0).mean()), ' | '.join(row))
    # same but shift only g2c_y
    row=[]
    for d in [-0.005,0.005]:
        O2=Oh.copy(); O2[:,8]+=d; a2=act_w(Wbase,O2); row.append('g2c-only %+.1fcm: vz %.5f' % (d*100, vz(a2).mean()))
    print('   ', ' | '.join(row))
    # correlation of recorded hover vz with recorded g2c_y (per-episode means)
```
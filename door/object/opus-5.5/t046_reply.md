HYPOTHESIS: The target door mechanism has much higher joint friction (stiction) in the handle, and probably the hinge. The handle stays exactly still under contacts that move it in training, then jumps once the force overcomes the friction, and turning stalls near 0.9 rad when the fingers slip.

At first contact in training episode 0 the handle moves to -0.06 rad and the hinge jiggles by about 1 mm. In the target, the handle stays at -0.001 and the hinge at exactly 0.0000. In target episode 2 the handle sits still for 8 steps of contact, then jumps by 0.045 rad in one step, which is a classic stiction signature. The latch still releases at the same handle angle (0.99 rad) in both environments, so the latch geometry is unchanged. Now I will measure the handle's passive behaviour: how handle_qpos changes when the gripper is not near it, and how fast it springs back. I will also measure the hinge's passive behaviour once unlatched. A return to 0 that is the same or faster in the target than in training would point to a stronger spring. A handle that stays where it is left, while training shows smooth spring/damper motion, would point to friction.

```python
def passive(o, name, far=0.07):
    d = np.linalg.norm(o[:,:,S('handle_to_eef_pos')],axis=-1)
    h = o[:,:,hq][...,0]; dh = np.diff(h,axis=1)
    sel = (d[:,:-1]>far)&(d[:,1:]>far)
    print(name,'far steps',sel.sum())
    for lo,hi in [(-0.4,-0.1),(-0.1,0.05),(0.05,0.3),(0.3,0.7),(0.7,1.2),(1.2,1.6)]:
        s = sel&(h[:,:-1]>=lo)&(h[:,:-1]<hi)
        if s.sum()>0: print(f'  hq[{lo},{hi}) n={s.sum()} mean dhq/step {dh[s].mean():+.4f}  |dhq|<1e-4 frac {(np.abs(dh[s])<1e-4).mean():.2f}')
passive(otr,'TRAIN'); passive(otg,'TARGET')
# hinge passive: door unlatched (hq>1.0) or hinge>0.02 and eef far from door handle
for name,o in [('TRAIN',otr),('TARGET',otg)]:
    hgv = o[:,:,hg][...,0]; dhg=np.diff(hgv,axis=1)
    print(name,'hinge step-change distribution when 0.02<hinge<0.38:', np.percentile(dhg[(hgv[:,:-1]>0.02)&(hgv[:,:-1]<0.38)],[5,25,50,75,95]).round(4))
# target ep2 slip episode detailed
e=2; sl=slice(130,215,5)
print('tg ep2 t',list(range(130,215,5)))
print(' hq  ', otg[e,sl,hq].ravel().round(3)); print(' dist', np.linalg.norm(otg[e,sl,S('handle_to_eef_pos')],axis=-1).round(3))
print(' w   ', (otg[e,sl,gq][:,0]-otg[e,sl,gq][:,1]).round(3)); print(' grip', atg[e,sl,7].round(2))
```
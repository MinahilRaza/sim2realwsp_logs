HYPOTHESIS: The main cause is the target controller's ±0.15 per-component velocity cap, which distorts and halves the base motion, together with the real Spot's longer actuation lag (vy 0.5 s). Both act on a policy that latches its manoeuvres through its last_action input; Fix A removes the distortion and makes the lag about training-equivalent except for vy.

The release-event statistics are not a clean comparison: target rollouts spend far more time near e ≈ 0 after overshoots, so the yaw errors at release are drawn from different situations. The one robust signal is that latched segments last about twice as long in the target (median 6.9 s vs 3.3 s), as expected at half speed. To have a fundamentally different alternative to compare with Fix A, I will test a latch-weakening edit (Fix L). It scales the vy and wz last_action input columns by λ < 1 (on top of A), so the geometry overrides a running push sooner, which compensates for the residual lateral lag by releasing earlier. Offline I will measure, for λ = 0.9, 0.8, 0.7: (1) how often the edited policy's vy/wz sign differs from A's on all recorded target and training steps, where open-loop sign flips mark changed decisions; (2) in target over-rotation situations (latched vy while e < -5°, box within 0.4 m of the goal), the fraction of steps where Fix L would already release. A good alternative would release in a large share of the over-rotation steps while flipping few decisions elsewhere, especially in training situations that already work. If it flips many decisions broadly, it is too disruptive and A stays the better choice.

```python
def make_L(lam, base=None):
    W={n:(base or WAB)[n].copy() for n in NAMES}
    W['W0'][:,35:37]*=lam
    return W
for lam in [0.9,0.8,0.7]:
    WL=make_L(lam)
    for lab,Xall,Aall in [('target',Otg,Atg),('train',Otr,Atr)]:
        Xe=Xall.copy(); Xe[:,34:37]*=0.5
        if lab=='train': Xe[:,[0,1,5]]*=0.5
        a1=fwd(WAB,Xe); a2=fwd(WL,Xe)
        fl=[(np.sign(a1[np.abs(a1[:,j])>0.05,j])!=np.sign(a2[np.abs(a1[:,j])>0.05,j])).mean() for j in (1,2)]
        msg='lam %.1f %-6s sign flips vy %.3f wz %.3f'%(lam,lab,*fl)
        if lab=='target':
            e=np.rad2deg(np.arctan2(Xall[:,44],Xall[:,45])); gd=np.hypot(Xall[:,31],Xall[:,32])
            m=(Aall[:,1]<-2)&(e<-5)&(gd<0.4)    # latched rightward push while over-rotated
            m2=(Aall[:,1]>2)&(e>5)&(gd<0.4)
            msg+=' | over-rot steps (vy<-2,e<-5): n=%d release frac %.3f ; mirror (vy>2,e>5): n=%d release frac %.3f'%(m.sum(), (a2[m,1]>0).mean(), m2.sum(), (a2[m2,1]<0).mean())
            msg+=' | correct pushes (vy<-2,e>5): n=%d released frac %.3f'%(((Aall[:,1]<-2)&(e>5)&(gd<0.4)).sum(), (a2[(Aall[:,1]<-2)&(e>5)&(gd<0.4),1]>0).mean())
        print(msg)
```
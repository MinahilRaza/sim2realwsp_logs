HYPOTHESIS: The target pot is ~20% larger and heavier (bar/rim/wall 2.8 cm higher, 1.4 cm further out relative to the robots). The policy's feedforward descend-and-retract approach, whose retract and descent are both driven mainly by the saturated shoulder joint, reaches rim/bar-top level before the fingers straddle the bar and wedges. The proprioceptive hold set-point leaves the bottom marginal.

Run 70 shows that increasing the perceived outward error to speed the retract does not help: crossing-ok stays at 0.18-0.32. The coupled descent simply arrives sooner, and training gets worse. It also exposes that my geometric "clean approach" metric is too strict: the original policy scores only 0.40 for both robots in training, versus 90% real success. That is plausibly because large lateral offsets (−4 to −5 cm, near the ends of the 9 cm bar) change which part of the loop the fingers meet.

Before investing in a complex gated controller (which would also need a bilinear out-error gate), I want a better-grounded picture of which target starts fail. I will relate recorded target success and wedge occurrence, and training wedges, to the initial pot yaw and position. If failures depend strongly on yaw, the relevant geometry involves the side bars or lateral offsets, and a different (perhaps simpler) mechanism is at work. If not, the uniform clearance deficit is confirmed.

```python
def pot_yaw(O): 
    qq = O[..., 3:7]; return np.degrees(Rot.from_quat(qq.reshape(-1,4)).as_euler('xyz')[:, 2]).reshape(qq.shape[:-1])
yaw_tg = pot_yaw(Otg[:, 0]); yaw_tr = pot_yaw(Otr[:, 0])
R0g = potframe(Otg, 0); R1g = potframe(Otg, 1)
print("TARGET per episode: seed, yaw, pot xy (cm), start rel r0 (out,lat,up), r1, success")
for e in np.argsort(yaw_tg):
    print(f"  s{int(sd_tg[e]):2d} yaw {yaw_tg[e]:6.1f}  pot ({Otg[e,0,0]*100:5.1f},{Otg[e,0,1]*100:5.1f})  r0 {np.round(R0g[e,0]*100,1)} r1 {np.round(R1g[e,0]*100,1)}  succ {int(S_tg[e])}")
# training: wedge (robot0) and success vs yaw bins
R0t = potframe(Otr, 0); jr = jam_region(R0t[:, :200]); dw0 = np.array([np.max(np.convolve(jr[e].astype(float), np.ones(10), 'valid')) >= 10 for e in range(100)])
bins = [-61, -30, -10, 10, 30, 61]; b = np.digitize(yaw_tr, bins)
print("TRAIN by yaw bin: (bin, n, success, r0 wedge frac, mean start rel_out r0, r1)")
for i in range(1, len(bins)):
    m = b == i
    print(f"   [{bins[i-1]},{bins[i]})  n={m.sum():2d}  succ {S_tr[m].mean():.2f}  wedge0 {dw0[m].mean():.2f}  start out r0 {R0t[m,0,0].mean()*100:5.1f}  r1 {potframe(Otr[m],1)[:,0,0].mean()*100:5.1f}")
```
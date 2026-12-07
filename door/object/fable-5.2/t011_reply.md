HYPOTHESIS: The target handle is harder to move or to hold than the training one — the candidates are higher handle-joint resistance (spring or friction), lower hand-lever contact friction, or a few-millimetre smaller lever — and the palm, pushing with the same effort, slides off the lever before the latch releases.

Run 10 corrects my previous reading. At the first handle motion in target, the closest hand point is at the nominal lever's top-front edge near the tip, with a gap of about -1.3 mm (median), against +1.2 mm in training. So the target lever is at most a couple of millimetres different in size, not grossly shorter. A deeper press before the handle first moves, and a grazing palm contact that jams the handle in training but passes smoothly in target, both fit a handle that resists more or a contact that grips less. To separate these, I will compute a hand-to-lever gap time series for every episode and extract (a) segments where the handle moves freely with the hand clear of it, to compare spring-return dynamics and rest positions between environments, and (b) how much the palm slides along the lever while in contact. Faster spring-back or a narrower rest band in target would indicate a stiffer spring; equal free dynamics with more sliding would indicate lower contact friction.

```python
def gap_series(D, i):
    ts = np.arange(500)
    H = hand_pts_handle_frame(D, i, ts)
    g = np.full(500, np.inf)
    for k in H:
        g = np.minimum(g, box_dist(H[k], LEV_LO, LEV_HI).min(axis=1))
    return g
GAP_TR = np.array([gap_series(TR, i) for i in range(100)])
GAP_TG = np.array([gap_series(TG, i) for i in range(20)])
print('gap computed', GAP_TR.shape, GAP_TG.shape)

# (a) free-motion segments: hand clear of lever by > 8 mm, |q| > 0.05 at segment start, length >= 4
def free_segments(D, GAP, n, clear=0.008):
    segs = []
    for i in range(n):
        q = D['obs'][i, :, 13]; h = D['obs'][i, :, 6]
        m = (GAP[i] > clear)
        t = 0
        while t < 499:
            if m[t] and abs(q[t]) > 0.08:
                t1 = t
                while t1 + 1 < 500 and m[t1 + 1]: t1 += 1
                if t1 - t >= 4: segs.append((i, t, t1))
                t = t1 + 1
            else: t += 1
    return segs
seg_tr = free_segments(TR, GAP_TR, 100); seg_tg = free_segments(TG, GAP_TG, 20)
print('free segments train', len(seg_tr), 'target', len(seg_tg))
def show(D, segs, nm, kmax=8):
    for (i, a, b) in segs[:kmax]:
        q = D['obs'][i, a:min(b + 1, a + 30), 13]
        print(f'{nm} ep {i} t {a}-{b} hinge {D["obs"][i, a, 6]:.3f}: q =', np.round(q, 3))
show(TR, seg_tr, 'train'); show(TG, seg_tg, 'target', kmax=14)
```
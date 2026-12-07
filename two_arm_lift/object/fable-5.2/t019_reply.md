HYPOTHESIS: The target pot is larger (body half-size 0.084 m vs 0.07 m; rim and handle bars 2.8 cm higher, handles 1.4 cm farther from the centre), while the policy descends feed-forward along a path timed in absolute robot coordinates, so its open fingers reach the height of the rim and bar tops about 15 steps too early, before horizontal alignment is finished, land on top of the rim or a bar and stay pressed there; the absolute hold height also leaves too little lift clearance.

With the finger model the predictor is validated for the contact-free approach: against recorded training paths the median gripper position error is 0.6-0.7 mm at step 5, 1-2 mm at step 10 and 3-5 mm at step 25, and it only departs after contact begins (pot first moves around step 26-40). In the target the prediction separates from the recording from about step 10-15, which is itself consistent with early contact there. Now I will define the touchdown yardstick on recorded data: at the moment a fingertip plane reaches bar-top height, the signed horizontal distance from each finger pad to the nearest solid footprint (body, side bars, main bar), and whether the two fingers have a bar between them. I will check on the recordings that this separates approaches that end in a grasp from those that stall (training with half-size 0.07, target with 0.084), and that the predictor's free-space paths give the same answer as the recordings for training. If the yardstick tracks grasp outcomes, I can use it to evaluate candidate edits.

```python
TIP = 0.010
def rect_sd(x, y, x0, x1, y0, y1):
    """signed distance (negative inside) from points to axis-aligned rectangle"""
    dx = np.maximum(x0 - x, x - x1); dy = np.maximum(y0 - y, y - y1)
    outside = np.sqrt(np.maximum(dx, 0)**2 + np.maximum(dy, 0)**2)
    inside = np.minimum(np.maximum(dx, dy), 0)
    return outside + inside

def solid_sd(x, y, b):
    """signed horizontal distance to union of body, side bars, main bar of own handle (handle at +y)"""
    d = rect_sd(x, y, -b, b, -b, b)
    d = np.minimum(d, rect_sd(x, y, 0.035, 0.055, b, b + 0.09)); d = np.minimum(d, rect_sd(x, y, -0.055, -0.035, b, b + 0.09))
    d = np.minimum(d, rect_sd(x, y, -0.055, 0.055, b + 0.08, b + 0.10))
    return d

def seg_hits_rect(p, q, x0, x1, y0, y1, n=21):
    ts = np.linspace(0, 1, n)[:, None]
    X = p[None, :, 0] * (1 - ts) + q[None, :, 0] * ts; Y = p[None, :, 1] * (1 - ts) + q[None, :, 1] * ts
    return ((X >= x0) & (X <= x1) & (Y >= y0) & (Y <= y1)).any(0)

def touchdown(obs_seq, r, b, tmax=None):
    """obs_seq [N,T,119]. Returns dict: t_touch (first step where lower fingertip <= bar top), sd at touch (min over fingers of signed distance of pad to solid),
    straddle at touch (a bar lies between the pads), eef local at touch"""
    N, T = obs_seq.shape[:2]; T = T if tmax is None else min(T, tmax)
    loc, eloc = tips_local(obs_seq[:, :T], r, tip=TIP)          # tips [N,T,2,3]
    low = loc[..., 2].min(-1)                                    # lower tip height
    crossed = low <= b + 0.0005
    tt = np.where(crossed.any(1), crossed.argmax(1), -1)
    out = dict(t=tt, sd=np.full(N, np.nan), straddle=np.zeros(N, bool), eloc=np.full((N, 3), np.nan), minlow=low.min(1) - b)
    ii = np.where(tt >= 0)[0]
    pts = loc[ii, tt[ii]]                                        # [n,2,3]
    sdv = solid_sd(pts[..., 0], pts[..., 1], b)                  # [n,2]
    out['sd'][ii] = sdv.min(-1); out['eloc'][ii] = eloc[ii, tt[ii]]
    p, q = pts[:, 0, :2], pts[:, 1, :2]
    st = seg_hits_rect(p, q, 0.035, 0.055, b, b + 0.09) | seg_hits_rect(p, q, -0.055, -0.035, b, b + 0.09) | seg_hits_rect(p, q, -0.055, 0.055, b + 0.08, b + 0.10)
    out['straddle'][ii] = st
    return out

grasp_ever_tr = np.stack([(tr['phase_first_step'][:, 2] >= 0), (tr['phase_first_step'][:, 3] >= 0)], 1)
print('RECORDED TRAIN (b=0.07): touchdown stats per robot')
for r in (0, 1):
    td = touchdown(obs_tr, r, 0.07, tmax=120)
    ok = td['t'] >= 0
    print(f' robot{r}: crossed bar-top in {ok.mean():.2f} of episodes; t_touch pct 10/50/90 {np.nanpercentile(td["t"][ok], [10, 50, 90])}; sd at touch (mm) pct 5/10/25/50/75: {np.nanpercentile(td["sd"][ok], [5, 10, 25, 50, 75]) * 1000}; straddle share {td["straddle"][ok].mean():.2f}')
    gf = tr['phase_first_step'][:, 2 + r]
    early = (gf >= 0) & (gf <= 70)
    print(f'    grasp within 70 steps: {early.mean():.2f}; among straddle&sd>4mm: {early[ok & td["straddle"] & (td["sd"] > 0.004)].mean():.2f} (n={(ok & td["straddle"] & (td["sd"] > 0.004)).sum()}); among others: {early[~(ok & td["straddle"] & (td["sd"] > 0.004))].mean():.2f} (n={(~(ok & td["straddle"] & (td["sd"] > 0.004))).sum()})')
    print('    sd (mm) for episodes without early grasp:', np.round(td['sd'][~early] * 1000, 1), ' straddle:', td['straddle'][~early].astype(int))
print('\nRECORDED TARGET (b=0.084)')
for r in (0, 1):
    td = touchdown(obs_tg, r, 0.084, tmax=120)
    gf = tg['phase_first_step'][:, 2 + r]
    for i in range(20):
        print(f'  seed {seeds_tg[i]:2d} r{r} succ {int(succ_tg[i])} grasp_first {gf[i]:4d}  t_touch {td["t"][i]:3d}  sd {td["sd"][i]*1000:6.1f} mm  straddle {int(td["straddle"][i])}  min lower-tip height above top {td["minlow"][i]*1000:6.1f} mm')
```
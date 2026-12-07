HYPOTHESIS: the target pot is ~20% larger (rim/handles 2.8 cm higher, 1.4 cm further out); the policy's descent is a saturated open-loop shoulder swing that ends only near/at the bar, so with the raised rim the fingertips reach rim/handle-top level ~12 steps earlier than in training while still over the handle loop, and the downward push plus friction wedges the arm there.

The finger positions at the stalls are spread over the loop interior (inward 60-110 mm, along −30…+90 mm) at fingertip height ≈ bar top/rim level, so the common factor is "fingertips pressed onto some part of the loop/rim while the shoulder keeps pushing down" (friction then blocks lateral sliding), rather than one specific edge. I will therefore derive an empirical stall criterion from training: the eef's inward/along offsets when it crosses bar+20 mm and bar+15 mm in successful training approaches versus the target stall offsets. If training crossings happen within a clearly smaller lateral offset than the target stalls, I can use "lateral offset at the bar+20 mm crossing" as the metric to score surrogate arcs of candidate edits.

```python
def crossing_stats(O, eps, h):
    rows=[]
    for e in eps:
        for r in (0,1):
            R=rel_traj(O,e,r); tt=np.where(R[:,2]<h)[0]
            if len(tt): rows.append([r, tt[0], R[tt[0],0]*1000, R[tt[0],1]*1000])
    return np.array(rows)
tr_succ=[e for e in range(100) if tr['success'][e]]
for h in [0.025,0.020,0.015]:
    c=crossing_stats(O_tr,tr_succ,h)
    print(f'TRAIN successes, first crossing of bar+{h*1000:.0f}mm: n={len(c)}, inward pct 10/50/90 = {np.round(np.percentile(c[:,2],[10,50,90]),0)}, |along| pct = {np.round(np.percentile(np.abs(c[:,3]),[10,50,90]),0)}, t pct {np.round(np.percentile(c[:,1],[10,50,90]),0)}, frac inward>30mm {np.mean(c[:,2]>30):.2f}, frac inward>45 {np.mean(c[:,2]>45):.2f}')
c=crossing_stats(O_tg,range(20),0.020)
print('TARGET first crossing of bar+20mm: inward', np.round(c[:,2],0), '\n   along', np.round(c[:,3],0), '\n   t', c[:,1].astype(int))
# did the target robot grasp eventually? relate to crossing inward
gr = np.array([[tg['phase_first_step'][k,2+r] for r in (0,1)] for k in range(20)]).ravel()
ci = c[:,2]
for thr in [20,30,40,50]:
    m=ci>thr; print(f'target: inward>{thr}: n={m.sum()}, grasp within 100 steps: {np.mean((gr[m]>=0)&(gr[m]<100)):.2f} | inward<={thr}: n={(~m).sum()}, grasp<100: {np.mean((gr[~m]>=0)&(gr[~m]<100)):.2f}')
```
HYPOTHESIS: The target carton is about 3.7 cm shorter, with its centre 1.85 cm lower. The policy closes its gripper at the absolute hand height it learned for the 16 cm carton, which is at or above the short carton's top, so it grasps air or tips the carton.

The current WE matches build_edit(Delta=0.037, s=0.0185) to within 0.001 in b0. Delta is the drop of the carton top (top = 0.80 + 2·(centre − 0.80), 0.962 → 0.925) and s is the drop of the carton centre at rest. The run 80 evaluator was inline code, so I will rewrite it. It rolls out the closed-loop approach surrogate from step 30 for each of the 100 training initial states, with the carton moved down 1.85 cm into target geometry. It records the first step where the finger opening falls below 49 mm (the carton width), the depth of the grip site below the carton top there, and the horizontal offset. If this reproduces run 80's BASE target 0.34 good / 0.48 above and WE at about 0.94, the evaluator is equivalent. I also time it so the Delta sweep fits in the next run, and print the target failure modes so I know which failures the grasp-height fix should address.

```python
import time
def top_of(zc): return 0.80 + 2*(zc-0.80)
def make_set(src, s_world, eps):
    Os, As = [], []
    for e in eps:
        o = src['obs'][e].copy(); a = src['actions'][e]
        if s_world != 0:
            o[:,9] -= s_world
            Rm_ = Rot.from_quat(o[:,52:56]).as_matrix()
            o[:,0:3] += np.einsum('nji,j->ni', Rm_, np.array([0,0,-s_world]))
        Os.append(o); As.append(a)
    return Os, As
def eval_close(W, Os, As, t0=30, N=150, thr=0.049):
    res = []
    for o, a in zip(Os, As):
        Zr, GOr, Ar, OO = rollout(W, o, a, t0, N, shift=1, return_obs=True)
        k = np.argmax((GOr < thr) & (np.arange(N) > 0))
        if k == 0: res.append((np.nan, np.nan, np.nan)); continue
        zc = o[t0,9]; dep = top_of(zc) - OO[k,51]
        hd = np.linalg.norm(OO[k,49:51] - o[t0,7:9])
        res.append((t0+k, dep, hd))
    return np.array(res)
def report(res, lab):
    d = res[:,1]; good = np.nanmean(np.where(np.isnan(d), 0, d >= 0.015)); above = np.mean(d < 0)
    print(f"{lab:28s} good {good:.2f} above {above:.2f} never {np.mean(np.isnan(d)):.2f} | hd med {1000*np.nanmedian(res[:,2]):.1f}mm p90 {1000*np.nanpercentile(res[:,2],90):.1f}mm | depth med {100*np.nanmedian(d):.1f}cm p10 {100*np.nanpercentile(d,10):.1f} | step {np.nanmedian(res[:,0]):.0f}")
    return good, above
SETS = {'TGT(100 transpl)': make_set(tr, 0.0185, range(100)), 'TRAIN(100)': make_set(tr, 0.0, range(100))}
W_F2 = build_edit(0.037, 0.0185)[0]
t1 = time.time()
for lab, (Os, As) in SETS.items():
    report(eval_close(W_orig, Os, As), 'BASE '+lab)
    report(eval_close(W_F2, Os, As), 'F2(.037,.0185) '+lab)
print('time', round(time.time()-t1,1))
print(tgl[['seed','label','episode_return','reach','grasp','lift','carry','place','back_off']].to_string())
```
HYPOTHESIS: unknown

The target success rate is 10% against 94% in training, and the mean return is 126 against 347. Those failing returns are around 90-110. That is roughly what a policy earns if it reaches the handle but does not turn it far, which points to the handle-turning phase. I'll compare matched episodes: reach distance, handle angle, and hinge angle over time, plus a field-by-field comparison of obs and action statistics to find what actually differs between the environments.

```python
O_tr, A_tr, R_tr = tr['obs'], tr['actions'], tr['rewards']
O_tg, A_tg, R_tg = tg['obs'], tg['actions'], tg['rewards']
f = OBS_FIELDS
def fld(O, n): return O[..., f[n]]
# time courses for matched episodes 0..19
for name, O in [('train', O_tr[:20]), ('target', O_tg)]:
    d = np.linalg.norm(fld(O,'handle_to_eef_pos'), axis=-1)
    hq = fld(O,'handle_qpos')[...,0]; hg = fld(O,'hinge_qpos')[...,0]
    print(name)
    for t in [0,20,50,100,150,200,300,499]:
        print(t, 'd=%.3f'%d[:,t].mean(), 'handle=%.3f'%hq[:,t].mean(), 'hinge=%.3f'%hg[:,t].mean())
# per-field mean differences in normalised units at all steps
x_tr = normalize(O_tr[:20].reshape(-1,64)); x_tg = normalize(O_tg.reshape(-1,64))
names=[]
for n,s in f.items():
    for i in range(s.start, s.stop): names.append(f"{n}[{i-s.start}]")
diff = x_tg.mean(0)-x_tr.mean(0)
idx = np.argsort(-np.abs(diff))[:15]
for i in idx: print(i, names[i], 'tr %.3f tg %.3f'%(x_tr.mean(0)[i], x_tg.mean(0)[i]))
# initial obs diff (t=0)
print('t=0 diffs max abs', np.abs(O_tg[:,0]-O_tr[:20,0]).max(0).round(4))
print('actions mean tr', A_tr[:20].mean((0,1)).round(3)); print('actions mean tg', A_tg.mean((0,1)).round(3))
```
HYPOTHESIS: a 2-step action delay plus a ~1.25x stiffer joint controller makes the policy's high-gain loop unstable (small-signal modes |λ| 1.12–1.36 at period 7–10). The arm wobbles and descends about 8 steps too early relative to its lateral convergence (xy error 26 mm versus 12 mm when 14 mm above the cube), so it pushes the cube, grasps badly and later drops it.

The edit is saved and reproduces M1 exactly. Under the target dynamics, all 100 training and 20 target episodes are stable in reach and pregrasp (worst 0.950; originally 0 of 100 training episodes were). In the hold, 88% of training episodes are below 1, with a worst case of 1.048, so some mild residual wobble is possible there. One link in my story is still inferred: I showed that the target wobbles and that it fails, but I never compared wobble between failed and successful target episodes. I now check that directly, along with grasp lateral error, early close and open-run length. If failures do not differ from successes, I must say that the wobble is a shared cause and that the outcome depends on chance or on the start state. I also test the claim "8 steps too early" at matched heights, per episode.

```python
S_=ta['success'].astype(bool)
def hf(x): return np.sqrt((np.diff(x,axis=1)**2).mean(axis=(1,)))   # per-episode per-joint rms step change
rows=[]
for e in range(20):
    o=T[e]; a=At[e]; w_=o[:,56]-o[:,57]
    vw=np.sqrt((o[20:70,31:38][:,[0,2,4,5,6]]**2).mean())
    zt=-o[:,9]; k=np.argmax((zt<.014)&(np.arange(500)>30)); xy=np.linalg.norm(o[k,7:9]); yv=np.abs(o[k,8])
    fc=np.argmax(a[30:,7]>0)+30; nclose=(a[30:70,7]>0).sum()
    rest=o[0+10,:3]; mv=np.linalg.norm(o[60:95,:2]-o[10,:2],axis=1).max()
    orun=max(runs(a[100:,7]<0) or [0])
    kt=np.argmax((-O[e,:,9]<.014)&(np.arange(500)>30)); xyt=np.linalg.norm(O[e,kt,7:9])
    rows.append((S_[e],vw,k,xy*1e3,yv*1e3,kt,xyt*1e3,nclose,mv*1e3,orun))
df=pd.DataFrame(rows,columns=['succ','wobble_v','t_z14','xy_mm','y_mm','t_z14_train','xy_train_mm','n_close_30_70','cube_push_mm','max_open_run'])
df['seed']=sd; print(df.round(3).to_string()); print(df.groupby('succ').agg(['median','mean']).round(3).T)
from scipy.stats import mannwhitneyu
for c in ['wobble_v','xy_mm','y_mm','n_close_30_70','cube_push_mm','max_open_run']: print(c,'Mann-Whitney p=%.3f'%mannwhitneyu(df[c][~df.succ],df[c][df.succ]).pvalue)
```
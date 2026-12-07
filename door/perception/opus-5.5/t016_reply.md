HYPOTHESIS: The main cause of target failures is the constant +1 cm world-x offset of the handle_pos sensor. It shifts the approach set point and causes the collision stall; the 3 mm white noise is a minor secondary perturbation.

Noise matters much less than the bias. Per-step action std from 3 mm noise is 0.006–0.05 and unbiased. The 1 cm bias causes systematic shifts 2–4× larger (e.g. a[3] 0.126 vs 0.039, a[7] 0.153 vs 0.047). The resulting eef jitter is about 0.1 mm per step, about 0.6–0.75 mm over 30 steps even without feedback correction, versus about 12 mm of systematic shift from the bias. So after Fix A the target should behave close to training (about 94%), with a small extra risk from noise. Next I'll look at all 6 training failures plus target ep 12 (handle turned to 0.51, door never opened) to see whether the residual failures are the same x-clearance stall or something else. If all training failures are the same small-x-clearance stall, the policy's x margin is narrow even in training, and a residual sensor error or noise could still push episodes into it. That would justify comparing a second, margin-based fix.

```python
fails=np.where(tr['success']==0)[0]; print('train failures', fails, tr['episode_return'][fails].round(1))
th_all = o_tr[:,0,3:6]   # true handle for all train eps
rows=[]
for i in range(100):
    o=o_tr[i]
    te36=th_all[i]-o[36,49:52]; te42=th_all[i]-o[42,49:52]
    rows.append((i,int(tr['success'][i]),*te36.round(3),*te42.round(3), round(o[42,60],3), round(np.abs(o[:,13]).max(),2), round(o[:,6].max(),3)))
D=pd.DataFrame(rows,columns=['ep','succ','x36','y36','z36','x42','y42','z42','g42','hqmax','hgmax'])
print(D[D.succ==0].to_string())
print('successes x36 quantiles', D[D.succ==1].x36.quantile([0,0.05,0.25,0.5,0.75,0.95,1]).round(3).values)
print('successes z36 quantiles', D[D.succ==1].z36.quantile([0,0.05,0.5,0.95,1]).round(3).values)
# target ep12 details around 40..140
for t in range(36,150,8):
    o=o_tg[12]; print(t,'true',(true_h[12]-o[t,49:52]).round(3),'obs',o[t,10:13].round(3),'hq %.2f hg %.3f g %.3f'%(o[t,13],o[t,6],o[t,60]),'a',tg['actions'][12,t].round(2))
```
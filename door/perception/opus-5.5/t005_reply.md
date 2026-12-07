HYPOTHESIS: In the target environment the handle_pos observation (and so handle_to_eef) is corrupted by sensor noise, about 3 mm of per-step jitter plus apparently a per-episode bias of up to about 1.5 cm. The policy's handle-tracking reach/grasp pathway follows the noisy reading, misses the handle, or dithers.

The result confirms the observation is corrupted, not the geometry. In the target, handle_pos − door_pos jitters by about 3.3 mm per step while the door is stationary. In training it is perfectly constant. door_pos, joints and eef are noise-free, and handle_to_eef is computed consistently from the noisy handle_pos. Episode 0 also seems to have a mean shift of about +1 cm in x on top of the jitter, so I need to separate bias from white noise. For each target episode I'll take the pre-contact window (door and handle static), use the true offset from the matched training episode, and compute the per-episode mean error (bias) and per-step std. I'll also check autocorrelation of the error to see whether it's white or a slow drift. If the biases are consistently non-zero and differ across episodes, the noise model is bias plus jitter. If they're near zero, it's white noise only.

```python
true_off = (o_tr[:20,0,3:6]-o_tr[:20,0,0:3])   # constant pre-contact in train
res=[]
errs_all=[]
for i in range(20):
    # pre-contact window: before handle starts turning in target, cap at 40
    hq = np.abs(o_tg[i,:,13]); T = min(40, int(np.argmax(hq>0.01)) if (hq>0.01).any() else 40)
    # true offset in train also static until contact; use train initial
    err = (o_tg[i,:T,3:6]-o_tg[i,:T,0:3]) - true_off[i]
    errs_all.append(err)
    ac = [np.corrcoef(err[:-1,k],err[1:,k])[0,1] for k in range(3)]
    res.append(np.r_[T, err.mean(0), err.std(0), ac])
res=np.array(res)
print(pd.DataFrame(res, columns=['T','bx','by','bz','sx','sy','sz','acx','acy','acz']).round(4).to_string())
E=np.concatenate(errs_all)
print('pooled mean', E.mean(0).round(4),'pooled std', E.std(0).round(4))
print('std of per-episode biases', res[:,1:4].std(0).round(4), 'mean within-ep std', res[:,4:7].mean(0).round(4))
```
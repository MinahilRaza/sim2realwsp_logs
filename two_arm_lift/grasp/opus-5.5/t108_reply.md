HYPOTHESIS: robot0's gripper in the target environment actuates at about 0.53× the training speed. The fingers therefore reach the handle bar about 4-6 steps later than in training while the arm lift stays on schedule. The single-gate anticipation (202/31, offset 0.30) restores contact timing to within about a step.

Replaying the recorded a7 commands through the gripper model shows that the ramp model is slightly fast in both environments. Real fingers reach gaps of 0.035/0.030 about 1 step later than the replay in target (median 0/+1/+1 at 0.042/0.035/0.030) and 1-2 steps later in training. In my contact-lag metric the target side is modelled and the training side is real, so the true target lag is about 1 step later than reported. F1g.30 thus lands at roughly +1 step (slightly late), the safer side given that early-high closes fail far more often. The original lands at about +5, matching the real +5 to +6. I keep amplitude 0.30. For the final report I want one comparison table across fundamentally different fixes, with numbers for both environments. The entries are: the original; constant bias F1 (b2[7] += 0.30, ungated anticipation); the saved F1g.30 (gated anticipation); best_3 (two-term); C2 (speed gate); and F2, the perception fix that scales robot0's finger-velocity input columns 67-68 by 1.9 = 1/0.53. Columns: target-gripper contact timing and high closes, training-gripper timing and high closes, hold and retry side effects, and the largest change in arm actions.

```python
WF1 = {k:v.copy() for k,v in W_orig.items()}; WF1['b2'][7] += 0.30
WF2 = {k:v.copy() for k,v in W_orig.items()}; WF2['W0'][:,67] *= 1.9; WF2['W0'][:,68] *= 1.9
def lag_contact_rr(Wd, r, a):
    return lag_contact_r(Wd, r, a)
tab = {'orig':W_orig, 'F1 const .30':WF1, 'F1g.30 (saved)':W30, 'best3':Wc3, 'C2 speed':C['C2 A.2+V.35'], 'F2 vel x1.9':WF2}
out_or = pre_out(W_orig, obs_tr).reshape(-1,16)
print('cand            | TARGET grip: lag med, ±2, <-5 | high close (hover) | TRAIN grip: lag med, <-5, high | hold flips | retry->close | max|d arm action| p99 (train obs)')
for nm,Wd in tab.items():
    lt = lag_contact_r(Wd, rg, ag); v=~np.isnan(lt); h = hz_at_close(Wd, obs_tr)
    lr = lag_contact_r(Wd, rt, at_); vr=~np.isnan(lr); hr = hz_at_close(Wd, obs_tr, rt, at_)
    o_ = pre_out(Wd, obs_tr).reshape(-1,16); pa=o_[:,7]
    darm = np.abs(np.clip(o_,-1,1)-np.clip(out_or,-1,1))[:, [i for i in range(16) if i not in (7,15)]].max(1)
    print(f'{nm:15s} | {np.nanmedian(lt):+.1f} {np.mean(np.abs(lt[v])<=2):.2f} {np.mean(lt[v]<-5):.2f} | {np.mean(h<-0.012):.2f} ({np.mean(h[hov_ep]<-0.012):.2f}) | {np.nanmedian(lr):+.1f} {np.mean(lr[vr]<-5):.2f} {np.mean(hr<-0.012):.2f} | {np.mean(np.sign(pa[holdm])!=np.sign(pa_or[holdm])):.4f} | {np.mean((pa_or[retry]<0)&(pa[retry]>0)):.3f} | {np.percentile(darm,99):.3f}')
```
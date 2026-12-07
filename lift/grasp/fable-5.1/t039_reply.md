HYPOTHESIS: the policy's lateral servo converges to a shrunken target (gripper x ≈ 0.57·cube x, y ≈ 0.68·cube y − 4 mm; lateral speed at the close ≈ 0) and the close is triggered by height alone, so off-centre cubes are grasped ~1 cm off-centre; the soft training contact tolerated this, the stiff target contact turns it into wedges/push-outs — amplifying the perceived cube displacement (cube_pos x/y input gain) should move the target to the true cube position.

The 2D table shows the close is gated by height (P ≈ 0.5–0.7 once z < 0.835 even at 10–15 mm offset) and the lateral speed at the close is ≈ 0.35 mm/step, so the residual is a static under-reach, i.e. a shrunken position map, which an input-gain correction of ≈1.5–1.75 on cube_pos x/y should straighten. I will now examine the effect of that gain across the whole approach (far/mid/late height bands) as the toward-cube command change via B, and in the hold phase as the change in the mean action over 50-step windows (to detect an induced drift), for k = 1.3/1.5/1.75, and also check how often the gripper sign flips in all phases; acceptable results are a toward-cube increase in the late approach, negligible drift in holds, and few sign flips.

```python
def approach_bands(Wd, label):
    out=[]
    for lo,hi in [(0.90,1.2),(0.86,0.90),(0.835,0.86),(0.80,0.835)]:
        mm = ontable & openf & (Otr[:,47]>=lo)&(Otr[:,47]<hi)
        idx=np.where(mm)[0][::3]; O_=Otr[idx]; off=O_[:,7:9]; u=off/np.maximum(np.linalg.norm(off,axis=1,keepdims=True),1e-6)
        a=policy_act(Wd,O_); a0=policy_act(current_weights(),O_); c=eef_cmd(a); c0=eef_cmd(a0)
        out.append(f'z[{lo},{hi}): toward {((c0[:,:2]*u).sum(1)).mean():.2f}->{((c[:,:2]*u).sum(1)).mean():.2f}mm, vert {c0[:,2].mean():.1f}->{c[:,2].mean():.1f}, P(close) {(a0[:,7]>0).mean():.2f}->{(a[:,7]>0).mean():.2f}')
    print(label); [print('   ',o) for o in out]
def hold_drift(Wd):
    diffs=[]; flips=[]
    for i in range(0,100,2):
        s=tr['is_success'][i]; 
        if s.sum()<150: continue
        ts=np.where(s)[0]; t0=ts[0]+40; t1=min(t0+50,ts[-1])
        if t1-t0<40: continue
        a=policy_act(Wd,otr[i,t0:t1]); a0=A_tr[i,t0:t1]
        diffs.append(a[:,:7].mean(0)-a0[:,:7].mean(0)); flips.append((np.sign(a[:,7])!=np.sign(a0[:,7])).mean())
    diffs=np.array(diffs); print(f'   hold windows: mean action shift per joint {diffs.mean(0).round(3)} (abs max over eps {np.abs(diffs).max(0).round(2)}), grip sign flips {np.mean(flips):.3f}')
for k in [1.3,1.5,1.75]:
    Wd=scale_cols_cur([0,1],k); approach_bands(Wd, f'cube_pos xy k={k}'); hold_drift(Wd)
```
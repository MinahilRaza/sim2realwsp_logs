HYPOTHESIS: The target pot's body is larger (centre +1.4 cm, handles/rim +2.8 cm and 1.4 cm further out). The policy's mostly absolute approach jams the open grippers on the handle loop, and its absolute hold height leaves the taller pot's bottom marginal at 10 cm.

Open-loop replay of the recorded actions through the model stays within ~0.5 cm in training through step 25. In target, robot0's error grows to 1.0 cm at step 20 and 3.3 cm at step 25. The dynamics model is sound, and the target divergence at steps 18–25 is the physical jam against the bigger pot, since nothing blocks the arm there in training. For a fix that reads the pot size from the observations, so the training environment stays unaffected, I want a linear size cue. The candidate is σ = mean(handle z) − pot z − 0.070: 0 for the training pot, 0.014 for the target pot. It is exact for an upright pot but shrinks with tilt. Next I'll measure its distribution over all recorded steps in both environments, split by phase (pot on table vs. lifted), along with a rotation-invariant but nonlinear alternative based on handle separation. Clean separation (training ≈ 0, target ≈ 0.014) in all phases would make σ usable as a gating signal.

```python
def sigma_z(O): return (O[...,9]+O[...,12])/2 - O[...,2] - 0.07
def sigma_sep(O): return np.linalg.norm(O[...,10:13]-O[...,7:10],axis=-1)/2 - 0.155
Otr = tr['obs']; Ptr = tr['phases']
for nm, O_, P_ in [('train', Otr, Ptr), ('target', To, Ptg)]:
    sz = sigma_z(O_); ss = sigma_sep(O_)
    lifted = O_[...,2] > (0.87 if nm=='train' else 0.884) + 0.02
    for lab, m in [('on table', ~lifted), ('lifted', lifted)]:
        print(nm, lab, 'n', m.sum(), 'sigma_z pct 1,10,50,90,99 (mm)', (np.percentile(sz[m],[1,10,50,90,99])*1000).round(2),
              ' sigma_sep (mm)', (np.percentile(ss[m],[1,10,50,90,99])*1000).round(2))
# tilt distribution in training when lifted
def tilt(O):
    x,y,z,w = O[...,3],O[...,4],O[...,5],O[...,6]
    return np.degrees(np.arccos(np.clip(1-2*(x*x+y*y), -1, 1)))
print('train tilt when lifted pct', np.percentile(tilt(Otr)[Otr[...,2]>0.89],[50,90,99]).round(1), ' target', np.percentile(tilt(To)[To[...,2]>0.904],[50,90,99]).round(1))
```
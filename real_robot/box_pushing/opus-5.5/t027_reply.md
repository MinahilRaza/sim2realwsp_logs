HYPOTHESIS: The main target difference is the ±0.15 per-component velocity cap (direction distortion averaging 10.6°, p90 17.7°) plus a longer base lag. A second candidate cause is that the level target body puts the forearm about 7 cm lower on the box than in training (where the robot pitches nose-up by 5°), which may change how the box reacts to pushes (tilting/pivoting) and what the policy reads in ee_to_box z.

Fix A behaves exactly as designed on all recorded observations. The arm outputs are unchanged (max diff 0.0), the velocity outputs are exactly halved, and the executed command has 0.00° direction error, versus 10.6° mean / 17.7° p90 for the original under the cap. Its median speed is only about 11% lower than the original (ratio 0.50 vs 0.56). Before saving, I want to look at the second candidate. A 5° nose-up pitch over the ~1 m lever to the forearm point raises it by about 0.087 m, which matches the ee_to_box z gap (0.161 vs 0.087). So the policy sees and pushes at a different height. I will (1) measure box tilt during pushing in training vs target (tilt angle from box_rot), excluding fallen boxes, and (2) on target observations, shift ee_to_box z by +0.074 m and measure the change in actions. If training boxes tilt substantially while the target box stays upright, the rotation mechanics differ physically. If shifting z changes the actions substantially, the forearm-height reading is a causal input pathway worth compensating.

```python
save_edit('W3', WA['W3']); save_edit('b3', WA['b3']); save_edit('W0', WA['W0'])
import shutil; shutil.copytree('/work/edited','/work/best_1',dirs_exist_ok=True)
def tilt(O): return np.rad2deg(np.arccos(np.clip(O[:,30],-1,1)))   # box_rot[2,2] -> tilt of box z axis
tt_tr=tilt(Otr); tt_tg=tilt(Otg)
Ntr=np.concatenate([tr['phases'][k,:int(tr['length'][k]),0] for k in range(100)]); Ntg=np.concatenate([tg['phases'][k,:int(tg['length'][k]),0] for k in range(16)])
print('box tilt deg pct 50/90/99  train', np.percentile(tt_tr,[50,90,99]).round(1), ' target', np.percentile(tt_tg,[50,90,99]).round(1))
print('train frac tilt>60 (fallen)', (tt_tr>60).mean().round(3), ' frac tilt 5-60', ((tt_tr>5)&(tt_tr<60)).mean().round(3), ' target frac tilt>5', (tt_tg>5).mean().round(4))
print('train near_box tilt pct 50/90', np.percentile(tt_tr[Ntr & (tt_tr<60)],[50,90]).round(1), ' target near', np.percentile(tt_tg[Ntg],[50,90]).round(1))
print('per-rollout fraction of train rollouts where box ever tilts > 60deg:', np.mean([ (tilt(tr['obs'][k,:int(tr['length'][k])])>60).any() for k in range(100)]))
print('ee_to_box z (near_box) train', np.percentile(Otr[Ntr & (tt_tr<10),21],[10,50,90]).round(3), ' target', np.percentile(Otg[Ntg,21],[10,50,90]).round(3))
X=Otg[::5].copy(); b=np.clip(fwd(W_orig,X),-1,1)
for dz in [0.03,0.074,0.1]:
    Xm=X.copy(); Xm[:,21]+=dz; d=np.clip(fwd(W_orig,Xm),-1,1)-b
    print('ee_to_box z +%.3f: mean|d|'%dz, np.abs(d).mean(0).round(3), ' mean d', d.mean(0).round(3))
```
HYPOTHESIS: the policy's lateral targeting has a systematic gain deficit — at the close the gripper's residual offset is proportional to the cube's displacement from the table centre (corr 0.97 in y, 0.78 in x), i.e. it under-reaches cubes away from the centre; the soft training contact tolerated this, the stiff target contact turns it into wedges and off-centre pushes.

The residual gripper-to-cube offset at the close is almost perfectly predicted by the cube's position (r = 0.97 for y, 0.78 for x), so the ~1 cm offsets are not noise but a learned under-reach (the policy stops between the table centre and the cube). This is exactly the kind of flaw that a perception-gain edit can address: if the policy perceives cube displacements as larger, it should reach farther. I will fit the slopes of the residual offset versus cube position (both environments), then test scaling the cube_pos x/y input columns (0, 1) by k = 1.2–1.6 on late-approach training states (z < 0.87, cube on table, fingers open): the "toward-cube" eef command (via B) should increase with k, the closing probability should not rise, and I will also check how hold-phase actions change, since the cube position is perceived differently there too.

```python
for env,s in [('TRAIN',so),('TARGET',sot)]:
    for ax in ['x','y']:
        b,a = np.polyfit(s[f'cube_{ax}0'], s[f'g{ax}@close'], 1)
        print(f'{env} g{ax}@close = {a:+.4f} + {b:.3f} * cube_{ax}0   (residual std {np.std(s[f"g{ax}@close"]-(a+b*s[f"cube_{ax}0"])):.4f})')
# late approach states
m_late = ontable & openf & (Otr[:,47]<0.87) & (Otr[:,47]>0.815)
idx=np.where(m_late)[0]; Os2=Otr[idx]; off2=Os2[:,7:9]; u2=off2/np.maximum(np.linalg.norm(off2,axis=1,keepdims=True),1e-6)
def scale_cols_cur(cols,k):
    Wd={n: current_weights()[n].copy() for n in ['W0','b0','W1','b1','W2','b2']}
    for c in cols: Wd['W0'][:,c]*=k
    return Wd
for cols,label in [([0,1],'cube_pos xy'),([0,1,7,8],'cube_pos xy + gtc xy'),([45,46],'eef_pos xy')]:
    for k in [1.0,1.3,1.6,2.0]:
        Wd=scale_cols_cur(cols,k); a=policy_act(Wd,Os2); cmd=eef_cmd(a)[:,:2]; proj=(cmd*u2).sum(1)
        ah = policy_act(Wd, Otr[Str][::10]); cmdh=eef_cmd(ah)
        print(f'{label:22s} k={k}: toward-cube cmd mean {proj.mean():.2f} mm (frac>0 {(proj>0).mean():.2f}), |cmd| {np.linalg.norm(cmd,axis=1).mean():.2f}; P(close) {(a[:,7]>0).mean():.3f}; HOLD mean cmd xyz {cmdh[:,:3].mean(0).round(2)} grip {ah[:,7].mean():.2f}')
```
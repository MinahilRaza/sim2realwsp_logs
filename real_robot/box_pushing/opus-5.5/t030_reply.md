HYPOTHESIS: The main target difference is the ±0.15 per-component velocity cap (fixed by Fix A) plus a longer base lag. A secondary difference is a box-fixed ~4.9° tilt in the target's box orientation, either a mocap rigid-body misalignment or a physical lean, that slightly biases the policy's box_rot input.

The mocap box centre sits at 0.346 m instead of 0.331 m, and the tilt varies by about ±1° between rollouts. Both fit a mocap frame offset, but also a box leaning by about 4.4° on one bottom edge (that would raise the centre to ≈0.353 m). To tell them apart, I will compare the tilt and centre height at rest (first 50 steps, robot far from the box) with the values during pushing (near_box), and check how they co-vary over time. A constant tilt at rest and during pushing, independent of contact, means a measurement offset, and an exact linear input correction in W0's box_rot columns is justified. A tilt that changes with contact would be physical; then the policy is reading the box correctly and I should not 'correct' it.

```python
rows=[]
for k in range(16):
    p=P[k]; Rb=q2R(arr(p,'box_quat_xyzw',4)); v=Rb[:,2,:]; z=p['box_pos[2]'].values
    near=tg['phases'][k,:len(p),0]; tilt=np.rad2deg(np.arccos(np.clip(v[:,2],-1,1)))
    rest=slice(0,50)
    rows.append(dict(k=k, tilt_rest=tilt[rest].mean().round(2), tilt_near=tilt[near].mean().round(2) if near.any() else np.nan, tilt_far=tilt[~near].mean().round(2),
                     z_rest=z[rest].mean().round(3), z_near=z[near].mean().round(3) if near.any() else np.nan,
                     vy_rest=v[rest,1].mean().round(3), vy_near=v[near,1].mean().round(3) if near.any() else np.nan, corr_tilt_z=np.corrcoef(tilt,z)[0,1].round(2)))
print(pd.DataFrame(rows).to_string())
```
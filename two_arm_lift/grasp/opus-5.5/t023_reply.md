HYPOTHESIS: robot0's gripper is about 2x slower in the target. The policy's arm motion after a close command is timed for the fast gripper, so robot0's arm (and the pot, lifted on robot1's side) moves while robot0's fingers are still closing, and the handle is missed or mis-gripped.

The predicted grip-site motions from the fitted action map are small (about 0.3-0.6 mm/step upward) and the k = 1.8 velocity rescale reduces them only by about 0.2 mm/step. Yet in seed 72, d0 grows by about 5 cm in 10 steps (steps 36-46), far more than the predicted arm motion. Either the free (unloaded) arm moves much faster than the loaded-arm map predicts, or the handle itself moves away (robot1 lifting and tilting the pot, or robot0 pushing it). I will separate the two by printing the world positions of robot0's grip site and handle0, plus the pot position and tilt, for target seed 72 (steps 28-50) and seed 65 (steps 44-64), next to the training twins.

```python
def pos_table(d, e, t0, t1):
    o=d['obs'][e]; x_,y_,zq,w_ = o[:,3:7].T; tilt=np.degrees(np.arccos(np.clip(1-2*(x_**2+y_**2),-1,1)))
    rows=[]
    for t in range(t0,t1,2):
        rows.append(dict(t=t, eef0=np.round(o[t,54:57],3), h0=np.round(o[t,7:10],3), eef1=np.round(o[t,104:107],3), h1=np.round(o[t,10:13],3), tilt=round(tilt[t],1), g0=round(o[t,65]-o[t,66],4)))
    return pd.DataFrame(rows)
print('TARGET 72'); print(pos_table(tg,e72,28,52).to_string())
print('TRAIN 72'); print(pos_table(tr,72,28,52).to_string())
```
HYPOTHESIS: the target gripper's position target ramps ~3x more slowly, delaying finger closure and (via wind-up while the fingers are blocked) delaying release ~2-3x, while the policy's arm timing is configuration-driven, so grasps are missed/toppled and releases overshoot the compartment.

The frozen-position loop revealed a side effect of output scaling I had not considered: joints 0,2,4,6 are often *held* by a symmetric ±1 dither whose underlying pre-clip magnitudes are asymmetric (e.g. +3/−1.2), so after scaling the clipped actions no longer cancel and a held joint would drift (in the example joint 0's 12-step net went from +0.4 to +2.1). The loop itself is artificial (positions frozen), so I now quantify this on the recorded training trajectories: in 6-step windows where the original mean action of a joint is ≈0 (hold), what is the mean of the scaled actions, and how large is the implied drift velocity; and for windows with clear net motion, how often does the scaled net motion keep the sign.

```python
pre = out[:,:,:7]  # (100,500,7) pre-clip
a_o = np.clip(pre,-1,1); a_s = np.clip(0.25*pre,-1,1)
win=6; n=(500//win)*win
mo = a_o[:,:n].reshape(100,-1,win,7).mean(axis=2); ms = a_s[:,:n].reshape(100,-1,win,7).mean(axis=2)
hold = np.abs(mo)<0.1
print('fraction of windows that are "hold" (|mean orig action|<0.1) per joint:', hold.mean(axis=(0,1)).round(2))
for j in range(7):
    h = hold[:,:,j]
    drift = np.abs(ms[:,:,j][h])
    print(f'joint {j}: in hold windows, |mean scaled action|: median {np.median(drift):.3f}, 90pct {np.percentile(drift,90):.3f}  -> implied |v| 90pct {0.16*np.percentile(drift,90):.4f} rad/s')
move = np.abs(mo)>=0.3
sign_keep = (np.sign(ms)==np.sign(mo))[move].mean()
ratio = (ms/mo)[move]
print('moving windows (|mean orig|>=0.3): sign kept %.3f ; ratio median %.2f 10-90 %s' % (sign_keep, np.median(ratio), np.percentile(ratio,[10,90]).round(2)))
# where do hold windows occur (phase) and what are the asymmetric pre-clip values like?
j=0; h=hold[:,:,0]
pw = pre[:,:n,0].reshape(100,-1,win)[h]
print('joint 0 hold windows: example pre-clip sequences:\n', pw[:5].round(2))
print('mean of positive pre vs negative pre in hold windows (joint0):', pw[pw>0].mean().round(2), pw[pw<0].mean().round(2))
```
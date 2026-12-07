HYPOTHESIS: The target pot's body is larger (handles +2.8 cm higher and 1.4 cm further out). The policy's relative-height-driven descent brings the open gripper in low and ~4 cm inboard, and the arm then stalls while still commanding motion. That stall may come from contact with the pot/handle or from joint limits, and it prevents the grasp. Separately, the absolute hold height leaves the bottom marginal.

The finger axis is mostly lateral relative to the handle, so the grippers grasp a side bar of the handle loop near the outer corner (robot1 sits at lat ≈ −4.5 cm in training), not the outer bar. At the target stall points the side bar should lie between the open fingers, so a fingertip-on-bar collision is not obvious from this rough geometry. I'll examine the stall more carefully. For each target failure I'll print, per joint, the mean commanded offset (0.05·a), the mean actual joint motion and the distance to the Panda joint limits (remembered values, an assumption), at steps 60–150. I'll compare with the joint configurations at grasp in training. A joint pinned at a limit would point to a reachability problem. Free joints under persistent command would point to contact.

```python
lo = np.array([-2.8973,-1.7628,-2.8973,-3.0718,-2.8973,-0.0175,-2.8973]); hi = -lo.copy(); hi[3]=-0.0698; hi[5]=3.7525
for r in [0,1]:
    print(f'--- robot{r}')
    qtr = Ro[:, 45:80, 19+50*r:26+50*r].reshape(-1,7)
    print('train grasp q range (5-95 pct):', np.percentile(qtr,5,0).round(2), np.percentile(qtr,95,0).round(2))
    for e in np.where(~S)[0][:6]:
        qq = To[e, 60:150, 19+50*r:26+50*r]; aa = Ta[e, 60:150, 8*r:8*r+7]
        print(tseeds[e], 'q', qq.mean(0).round(2), 'cmd', (0.05*aa.mean(0)).round(3), 'motion', (qq[-1]-qq[0]).round(3), 'min dist to limit', np.minimum(qq-lo, hi-qq).min(0).round(2))
```
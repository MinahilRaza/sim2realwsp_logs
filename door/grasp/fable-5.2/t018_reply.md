HYPOTHESIS: The target gripper has a much lower finger force limit (finger speed capped at 0.050 m/s); the policy begins opening only as the fingertips arrive at the handle, and when finger 0 lands on the handle face before it is open far enough (about 0.035 m) the weak actuator cannot slide it outward under the arm's forward push, so the handle never enters the gripper; a looser hold during the pull is a secondary effect.

The gripper-frame traces make the grasp geometry clear. The arm sweeps sideways with closed fingers, the handle ends up about 1 cm off-centre toward finger 0, and the gripper then advances in depth; the handle only slips between the fingers once finger 0 is at least about 0.035 m open. In training episode 5, finger 0 reaches the handle at 0.023 m and forces its way out to 0.037 over ten steps while the arm pushes; in the target twin it stalls at 0.023 at the same pose and stays stuck. The training failures 49 and 78 are a different thing (fingers fully open, gripper stuck 4 cm short with a vertical misalignment), so they are not the gripper-speed problem. The fix that follows is for the gripper to be fully open before the advance: start opening about 4-6 steps earlier and without the hesitation. Only the gripper output needs to change, so I will look at how a[7] is assembled from the last hidden layer: per-unit contributions W2[7,j]*h1_j across the approach, to find the units that implement the opening trigger and those that implement the finger-velocity hesitation.

```python
def fwd(Wd, obs):
    x, pre0, h0, pre1, h1, out = policy_forward(Wd, obs)
    return h0, h1, out
# per-unit contribution to a7 over time (train, all episodes)
T = 80
H1 = np.zeros((100,T,256)); 
for e in range(100):
    H1[e] = fwd(W, To[e,:T])[1]
contrib = H1 * W['W2'][7][None,None,:]          # (ep, t, unit)
mean_c = contrib.mean(0)                          # (t, unit)
a7_mean = mean_c.sum(1) + W['b2'][7]
print('b2[7] =', W['b2'][7].round(3), ' |W2[7]| sum', np.abs(W['W2'][7]).sum().round(2), ' max', np.abs(W['W2'][7]).max().round(3))
print('mean a7 by t (16..48 step 2):', a7_mean[16:49:2].round(2))
# units ranked by change of contribution between t=20-22 and t=36-38
dc = mean_c[36:39].mean(0) - mean_c[20:23].mean(0)
order = np.argsort(dc)
print('total change', dc.sum().round(3))
print('top negative (drive opening):')
for j in order[:15]:
    print(f'  unit {j:3d} W2[7,j] {W["W2"][7,j]:+.3f} h1@t20 {H1[:,20:23,j].mean():+.2f} h1@t28 {H1[:,28:30,j].mean():+.2f} h1@t32 {H1[:,32:34,j].mean():+.2f} h1@t37 {H1[:,36:39,j].mean():+.2f} h1@t60 {H1[:,58:62,j].mean():+.2f}  dc {dc[j]:+.3f}')
print('top positive (oppose opening):')
for j in order[::-1][:10]:
    print(f'  unit {j:3d} W2[7,j] {W["W2"][7,j]:+.3f} h1@t20 {H1[:,20:23,j].mean():+.2f} h1@t28 {H1[:,28:30,j].mean():+.2f} h1@t32 {H1[:,32:34,j].mean():+.2f} h1@t37 {H1[:,36:39,j].mean():+.2f} h1@t60 {H1[:,58:62,j].mean():+.2f}  dc {dc[j]:+.3f}')
print('cumulative share of negative change by top-k units:', (np.cumsum(dc[order])[[4,9,19,39,79]]/dc[dc<0].sum()).round(2))
```
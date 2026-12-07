HYPOTHESIS: The target gripper's fingers are weak and slow (force-limited, about 0.05 m/s). The policy opens the gripper late in the approach, when the handle is already within finger 1's sweep. The weak finger is blocked by the handle, and the policy's gripper feedback loop, which reads finger velocity and position, then holds the jammed configuration.

The sensitivity scan shows that a7 is driven strongly by the gripper's own readings. The two largest single-input effects are finger 2 velocity and finger 2 position (+0.5 normalised SD shifts the a7 pre-activation by -0.16 and -0.12), followed by handle_to_eef x (-0.11) and arm joint velocities and accelerations. So the gripper is run as a closed feedback loop on finger motion: the dithering around zero is the policy regulating the integrated finger target. With a sign-integrated gripper, opening starts when this loop's balance tips negative. I want the hidden units that tip it. I'll compare layer-1 contributions to the a7 pre-activation (W2[7, j]·h1_j) a few steps before and after opening starts, across the 100 training episodes, and check that the main switching units are consistent across episodes. I'll also print the normalisation scale of the gripper inputs to convert these sensitivities into physical units.

```python
print('norm gripper mean', NORM['obs_mean'][60:64].round(4), ' std', np.sqrt(NORM['obs_var'][60:64]+NORM['epsilon']).round(4))
print('norm h2e mean', NORM['obs_mean'][10:13].round(3), ' std', np.sqrt(NORM['obs_var'][10:13]+NORM['epsilon']).round(3))
h1_tr = np.asarray(res_tr[4]).reshape(100,500,256); h1_tg=np.asarray(res_tg[4]).reshape(20,500,256)
W2 = W['W2']
pre_b, pre_a = [], []
for i in range(100):
    to = ct_tr.t_open[i]
    if to<10: continue
    pre_b.append(h1_tr[i,to-8:to-2].mean(0)); pre_a.append(h1_tr[i,to+2:to+8].mean(0))
pre_b=np.array(pre_b); pre_a=np.array(pre_a)
dc = (pre_a-pre_b)*W2[7]   # change in contribution to a7
mdc = dc.mean(0); cons = (np.sign(dc)==np.sign(mdc)).mean(0)
order = np.argsort(mdc)
print('total a7 pre change at opening', mdc.sum().round(3))
print('units most pushing toward open (negative):')
for j in order[:12]: print(f'  u{j:3d} dcontrib {mdc[j]:+.3f} consistency {cons[j]:.2f}  W2[7,j] {W2[7,j]:+.3f} h1 before {pre_b[:,j].mean():+.2f} after {pre_a[:,j].mean():+.2f}')
print('units pushing toward close:')
for j in order[-6:]: print(f'  u{j:3d} dcontrib {mdc[j]:+.3f} consistency {cons[j]:.2f}  W2[7,j] {W2[7,j]:+.3f}')
```
HYPOTHESIS: a pot-position sensor fault in the target (+9.8 mm x bias, about 3 mm white noise on all pot and handle position fields) corrupts the policy's handle-relative inputs, and the policy's reaction, probably in the gripper or arm commands near the grasp, makes grasps fail.

The corruption is small relative to the normalisation for absolute positions (0.03 to 0.07 sd per 3 mm), but larger for gripper-to-handle (about 0.12 sd per 3 mm, about 0.4 sd for the 10 mm bias), and those inputs are probably what drives the grasp. I will now measure the network's sensitivity directly. I will apply the target corruption (a common 3-vector added to all five pot-derived position fields) to the recorded training observations, then compare the policy's actions with and without it, split by phase (pre-reach, near-handle, grasped, lifted) and by action dimension, especially the gripper commands a[7] and a[15]. Separately I will apply the bias alone and the noise alone. If the gripper or arm actions near the handle change a lot, that confirms the failure path.

```python
W = current_weights()
POSF = ['pot_pos','handle0_xpos','handle1_xpos','gripper0_to_handle0','gripper1_to_handle1']
def corrupt(O, delta):
    O = O.copy()
    for nm in POSF: O[..., P[nm]] += delta
    return O
rng = np.random.default_rng(0)
Otr_flat = O_tr.reshape(-1,119)
ph_tr = tr['phases'].reshape(-1,6)
A0 = policy_act(W, Otr_flat)
bias_vec = np.array([0.0098,0,0])
noise = rng.normal(0,0.003,size=(Otr_flat.shape[0],3))
Ab = policy_act(W, corrupt(Otr_flat, bias_vec))
An = policy_act(W, corrupt(Otr_flat, noise))
Abn = policy_act(W, corrupt(Otr_flat, bias_vec+noise))
# phase groups: grasped both (grasp0&grasp1), near (reach0|reach1, not both grasped), lifted (lift)
g = {'all':np.ones(len(ph_tr),bool), 'both_grasp':ph_tr[:,2]&ph_tr[:,3], 'lift':ph_tr[:,4], 'not_grasp0':~ph_tr[:,2]}
for nm,mask in g.items():
    print(nm, mask.sum())
    for lab,A in [('bias',Ab),('noise',An),('both',Abn)]:
        print('  ',lab, 'mean|dA| per dim', np.round(np.abs(A-A0)[mask].mean(0),3))
```
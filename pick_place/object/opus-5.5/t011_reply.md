HYPOTHESIS: The target carton is about 3.7 cm shorter, with its top near 0.925 m. The policy's descent and close trigger are keyed to absolute hand height and arm configuration rather than to the carton's observed height, so it closes too high (on the gable top or on air).

The kinematic readout works. Commanded Cartesian displacement correlates with actual hand motion (r ≈ 0.85-0.9 horizontally, 0.66-0.8 vertically). The joints follow a lagged first-order response: dq_t ≈ 0.02-0.05·(0.05a_t) + 0.8·dq_{t-1}, R² 0.96-0.99, the same in both environments, so the arm dynamics are unchanged. Now I'll test causally which inputs drive the descent and close decision. On training states from 15 steps before to 5 steps after the first gripper closure, I'll apply three perturbations to the observation. (a) The carton is placed 1.84 cm lower, as in the target, with milk_pos and milk_to_eef_pos changed consistently. (b) Only the relative position milk_to_eef_pos is shifted. (c) Only eef_pos z is shifted. Then I'll compare the change in commanded vertical motion and gripper action. If (a) barely changes the actions while hand-height inputs matter, the policy ignores carton height, which confirms the mechanism.

```python
W = current_weights()
def act(obs, W=W): return policy_act(W, obs)
def windows(d, lo=-15, hi=5):
    rows=[]
    for e in range(d['obs'].shape[0]):
        o=d['obs'][e]; q=o[:,60]-o[:,61]
        tc=np.argmax((q<0.06)&(np.arange(500)>30))
        if tc==0: continue
        for t in range(max(tc+lo,1), min(tc+hi,499)): rows.append((e,t,t-tc))
    return np.array(rows)
wtr=windows(tr)
O=np.array([tr['obs'][e,t] for e,t,_ in wtr])
def shift_milk_z(O, dz, abs_=True, rel=True):
    O2=O.copy()
    if abs_: O2[:,9]+=dz
    if rel:
        R=Rot.from_quat(O[:,52:56]).as_matrix()  # approx (lag ignored, carton static)
        O2[:,0:3]+=np.einsum('nji,j->ni',R,np.array([0,0,dz]))
    return O2
def summarize(O, O2, label):
    a1=act(O); a2=act(O2)
    v1=cmd_disp(O,a1)[:,2]; v2=cmd_disp(O2,a2)[:,2]
    print(f'{label:35s} dvz_cmd mean {1000*(v2-v1).mean():+.2f} mm/step (base {1000*v1.mean():+.2f}), dgrip mean {(a2[:,7]-a1[:,7]).mean():+.3f} (base {a1[:,7].mean():+.3f}) |dA| {np.abs(a2-a1).mean():.3f}')
for dz in [-0.0184, -0.037, +0.0184]:
    summarize(O, shift_milk_z(O,dz), f'milk z {dz:+.4f} abs+rel')
    summarize(O, shift_milk_z(O,dz,abs_=False), f'milk z {dz:+.4f} rel only')
    summarize(O, shift_milk_z(O,dz,rel=False), f'milk z {dz:+.4f} abs only')
for dz in [0.0184, 0.037]:
    O2=O.copy(); O2[:,51]+=dz; summarize(O,O2,f'eef z {dz:+.4f} only')
```
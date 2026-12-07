HYPOTHESIS: The target carton is a scaled-down carton (origin 1.9 cm lower, top about 3.8 cm lower, narrower); the policy's grasp sequence closes the fingers on a timed, velocity-driven schedule with almost no height feedback, so the fingers clamp at a height suited to the tall carton — the gable of the short one — and the contact-triggered lift then carries off a carton that is barely held.

The weak height dependence of the gripper output is spread over many layer-2 units with opposing signs (negative contributions sum to -0.71, positive to +0.56, net -0.15 for +4 cm), and over many layer-1 units reading relative z, carton z and hand z together; there is no compact pathway to strengthen. Before deciding between an input-gain edit on the relative-z reading and a dedicated gate, I will measure how the outputs respond to large changes of the relative-z reading alone (equivalent to a gain k around a set point): if the gripper response stays monotonic and strong while the arm keeps descending, an input-gain edit is viable; if it saturates or reverses, it is not. I will also check how such a gain would distort the reading in other phases (holding, carrying, backing off).

```python
base = raw_out(W, Aall.astype(np.float32))
print('aligned pre-contact states (train+target): effect of shifting the rel_z reading alone')
print(' shift(m)   grip mean  frac close | a1    a3    a5 (clipped means) | cmd_dz mm | frac states with any |h0 preact|>3 change ...')
for dr in [-0.1, -0.05, 0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.6]:
    X3 = Aall.copy(); X3[:, 2] += dr; o3 = raw_out(W, X3.astype(np.float32)); cz = cart_cmd(X3, o3)[:, 2]
    print(f'  {dr:+.2f}     {o3[:, 7].mean():+.2f}     {(o3[:, 7] > 0).mean():.2f}     | {np.clip(o3[:, 1], -1, 1).mean():+.2f} {np.clip(o3[:, 3], -1, 1).mean():+.2f} {np.clip(o3[:, 5], -1, 1).mean():+.2f} | {cz.mean() * 1000:+.1f} | a0 {np.clip(o3[:, 0], -1, 1).mean():+.2f} a2 {np.clip(o3[:, 2], -1, 1).mean():+.2f} a4 {np.clip(o3[:, 4], -1, 1).mean():+.2f} a6 {np.clip(o3[:, 6], -1, 1).mean():+.2f}')
# rel_z distribution by phase (to see what a gain would do elsewhere)
def phase_relz(obs, ph, name):
    g = ph[:, :, 1]; placed = ph[:, :, 5]
    print(name, 'rel_z percentiles [1,10,50,90,99]: all', np.percentile(obs[:, 1:, 2], [1, 10, 50, 90, 99]).round(3), '| grasp', np.percentile(obs[:, 1:][g[:, :-1]][:, 2], [1, 10, 50, 90, 99]).round(3), '| after back_off', np.percentile(obs[:, 1:][placed[:, :-1]][:, 2], [1, 10, 50, 90, 99]).round(3))
phase_relz(obs_tr, ph_tr, 'train'); phase_relz(obs_tg, ph_tg, 'target')
```
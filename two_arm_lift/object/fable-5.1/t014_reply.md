HYPOTHESIS: the target pot body is scaled ~1.2 (rim/handles 2.8 cm higher, walls 1.4 cm further out); the policy's approach arc descends too early relative to its outward motion for the bigger pot, so the fingertips land on top of the rim/handle loop (stalls cluster at 15-25 mm above the bar centre = fingertip at rim/bar-top height) while still 3-9 cm inside the bar, and the weak impedance controller leaves the arm wedged there.

The stall points are remarkably consistent in height (up ≈ 15-26 mm above the bar, i.e. fingertips at the +10 mm rim/bar-top level) but spread in inward offset (30-87 mm) and often sit at along ≈ ±45 mm where the loop's side bars are; in training the gripper crosses that height at a median inward offset of ~2 cm (robot0) and arrives there at t≈24, so a ~3-6 cm larger lateral lead at that height is needed. To design an input-gain edit, I will measure the policy's local Cartesian gain: numerically perturb the g2h inputs (±5 mm, in the handle frame) in approach-phase observations and read the change in intended eef motion (via the validated Jacobian), separately for the vertical and the inward components. If the policy's descent is mostly driven by g2h_z and its outward motion by g2h_inward, then reducing the vertical input gain (or raising the lateral one) will reshape the arc to clear the rim while keeping the same convergence point (zero g2h).

```python
def cart_gain(o, robot, d=0.005):
    gs = F['gripper0_to_handle0'] if robot==0 else F['gripper1_to_handle1']
    R = handle_frame(o, robot)  # rows inward, along, up (world->handle frame)
    base = intended_motion(o, act(o[None])[0], robot)
    G = np.zeros((3,3))
    for i in range(3):   # perturb g2h along handle-frame axis i
        dv = R[i]*d      # world vector
        o2 = o.copy(); o2[gs] += dv      # handle appears displaced by +d along axis i => g2h += dv
        G[:,i] = (intended_motion(o2, act(o2[None])[0], robot) - base)/d
    return G, base
# average gain over approach-phase samples in TRAIN (t in 5..35), both robots
rng=np.random.default_rng(1)
for robot in (0,1):
    Gs=[]
    for _ in range(60):
        e=rng.integers(0,100); t=rng.integers(5,35); G,_=cart_gain(O_tr[e,t],robot); Gs.append(G)
    Gs=np.array(Gs); print(f'TRAIN robot{robot} mean gain d(intended motion)/d(handle displacement) [rows inward,along,up; cols inward,along,up]\n', np.round(Gs.mean(0),3), '\n std', np.round(Gs.std(0),3))
for robot in (0,1):
    Gs=[]
    for k in range(20):
        for t in range(5,20,3): G,_=cart_gain(O_tg[k,t],robot); Gs.append(G)
    Gs=np.array(Gs); print(f'TARGET robot{robot} mean gain\n', np.round(Gs.mean(0),3))
```
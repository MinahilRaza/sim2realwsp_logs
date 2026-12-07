HYPOTHESIS: The target environment has a 2-step action delay (arm and gripper) and a softer arm controller (kp about 19-20 instead of 50), which make the arm slower and the policy's velocity-based gripper gate too weak, so it closes early; the delayed loop also drives a slow limit cycle.

Run 47 shows the b0 change is exactly a linear correction, with residual 1e-16. It keeps each unit's pre-activation unchanged when the normalised velocity and acceleration inputs sit at one reference vector m. In m the velocities are -0.02 to -0.4 and the accelerations are about 0. m matches none of the global means or medians I tried. It is probably the mean over a particular subset of states, such as a phase or a time window. I'll test per-phase and per-window means over train and target data for a match below 1e-3. If none matches I'll fall back to a deterministic re-save using m as a documented constant, and record that in the notes.

```python
import numpy as np
cand = []
def add(name, X):
    if len(X) > 20:
        v = X[:, J].mean(0)
        cand.append((np.abs(v - m).max(), name, len(X)))

for nm_, D in [('train', tr), ('target', tg)]:
    obs = D['obs']; ph = D['phases']
    E, T = obs.shape[:2]
    X = normalize(obs.reshape(-1, 64)).reshape(E, T, 64)
    for k, pname in enumerate(['reach', 'grasp', 'lift', 'carry', 'place', 'back_off']):
        add(f"{nm_} phase {pname}", X[ph[..., k]])
        add(f"{nm_} NOT phase {pname}", X[~ph[..., k]])
    pre = ~ph[..., 1] & ~ph[..., 4]
    add(f"{nm_} pre-grasp&unplaced", X[pre])
    add(f"{nm_} grasp|lift|carry", X[ph[..., 1] | ph[..., 2] | ph[..., 3]])
    for a, b in [(0, 50), (0, 100), (0, 150), (0, 200), (0, 300), (50, 150), (100, 200), (20, 120), (10, 100), (30, 130)]:
        add(f"{nm_} steps {a}-{b}", X[:, a:b])
    spd = np.linalg.norm(obs[..., 35:42], axis=-1)
    for th in [0.02, 0.05, 0.1, 0.2]:
        add(f"{nm_} |v|>{th}", X[spd > th])
        add(f"{nm_} |v|<{th}", X[spd < th])
    # successful episodes only
    s = D['success'].astype(bool)
    add(f"{nm_} success eps all steps", X[s])
    add(f"{nm_} success eps steps<200", X[s][:, :200])
cand.sort(key=lambda r: r[0])
for r in cand[:12]:
    print(f"{r[0]:.4f}  {r[1]}  n={r[2]}")
print("m vel:", np.round(m[:7], 4), " m acc:", np.round(m[7:], 4))
```
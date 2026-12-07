HYPOTHESIS: the target's +1 cm world-x bias (plus 3 mm noise) on the observed pot/handle position makes robot0 believe it is horizontally misaligned, so it stops its descent 1–2 cm above the handle bar and closes on air or hovers; robot1 is less sensitive because the policy's learned response to a lateral error is asymmetric between the arms.

The forward-kinematics model reproduces both grip-site positions to 0.1 mm rms (base yaw ±90°, tool offset 96.5 mm along the flange z), so I can convert joint-position actions into commanded end-effector displacements via a numerical Jacobian. Now the counterfactual test on clean training observations in the approach phase of each robot (true gripper-to-handle distance < 6 cm, before the grasp): add the +1 cm x bias to the five pot-derived fields and measure the change in commanded eef displacement (world x, y, z) and in the gripper command, separately for robot0 and robot1; then do the same with 3 mm white noise. Confirmation would be a systematic reduction of robot0's downward command (positive Δz) under the bias, larger than for robot1.

```python
def jac(q, rob, eps=1e-6):
    base = np.array([0,-0.56,0.912]) if rob==0 else np.array([0,0.56,0.912])
    yaw, tool = fk_params[rob][0], fk_params[rob][1:4]
    p0 = panda_fk(q, base, yaw, tool)[0]
    J = np.zeros((3,7))
    for j in range(7):
        dq = np.zeros(7); dq[j]=eps
        J[:,j] = (panda_fk(q+dq, base, yaw, tool)[0]-p0)/eps
    return J
def cmd_disp(obs_batch, act_batch, rob):
    qsl = slice(19,26) if rob==0 else slice(69,76); asl = slice(0,7) if rob==0 else slice(8,15)
    return np.array([jac(o[qsl], rob) @ (0.05*a[asl]) for o,a in zip(obs_batch, act_batch)])
POTX = [0,7,10,13,16]
def add_bias_batch(O, bx=0.01):
    O=O.copy(); O[:, POTX] += bx; return O
def add_noise_batch(O, sd=0.003, seed=0):
    rng=np.random.default_rng(seed); O=O.copy(); n = rng.normal(0,sd,(len(O),3))
    for sl in [slice(0,3), slice(7,10), slice(10,13), slice(13,16), slice(16,19)]: O[:,sl]+=n
    return O
# approach-phase training samples
def approach_samples(rob, dmax=0.06):
    g2h = slice(13,16) if rob==0 else slice(16,19); gi = 2+rob
    Os=[]
    for s in range(100):
        o=tr['obs'][s]; gfirst = tr['phase_first_step'][s][gi]; tend = gfirst if gfirst>0 else 80
        d = np.linalg.norm(o[:tend, g2h],axis=1)
        idx = np.where(d<dmax)[0]
        Os.append(o[idx])
    return np.concatenate(Os)
for rob in (0,1):
    O = approach_samples(rob)
    A0 = policy_act(W, O); Ab = policy_act(W, add_bias_batch(O)); An = policy_act(W, add_noise_batch(O))
    d0 = cmd_disp(O, A0, rob); db = cmd_disp(O, Ab, rob); dn = cmd_disp(O, An, rob)
    ga = 7 if rob==0 else 15
    print(f"robot{rob}: n={len(O)} mean cmd disp clean (mm) {1000*d0.mean(0).round(4)}")
    print(f"   bias +1cm x: mean change (mm) {1000*(db-d0).mean(0).round(4)}  rms change {1000*np.sqrt(((db-d0)**2).mean(0)).round(3)}  grip cmd change mean {(Ab-A0)[:,ga].mean():+.3f} rms {np.sqrt(((Ab-A0)[:,ga]**2).mean()):.3f}")
    print(f"   noise 3mm   : mean change (mm) {1000*(dn-d0).mean(0).round(4)}  rms change {1000*np.sqrt(((dn-d0)**2).mean(0)).round(3)}  grip cmd change rms {np.sqrt(((An-A0)[:,ga]**2).mean()):.3f}")
    # bias in the other direction and double for linearity check
    for bx in (-0.01, 0.02):
        Ab2 = policy_act(W, add_bias_batch(O,bx)); db2 = cmd_disp(O, Ab2, rob)
        print(f"   bias {bx:+.2f} x: mean change (mm) {1000*(db2-d0).mean(0).round(4)} grip {(Ab2-A0)[:,ga].mean():+.3f}")
```
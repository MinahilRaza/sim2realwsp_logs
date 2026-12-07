HYPOTHESIS: The target arm has a weaker joint servo (kp about 25 instead of 50, critically damped) plus about 2 steps of action latency, so each action gives about 0.71 times the training joint speed and 0.5 times the static torque. On harder door placements the hand cannot hold its orientation against the lever while pressing it down: the wrist and shoulder tilt, the turn slows, and the policy stops pushing before the latch.

The geometry run shows how the hand fails:

- **Position tracks fine.** The handle site moves with the lever (per radian of turn: +0.07 m in x, −0.10 m in z), and the hand follows it within about 1 cm in every case.
- **Orientation does not.** Between handle 0.3 and 1.08, the hand's orientation (eef_quat component 2) changes by about 0.11 in training and target success, but by 0.20 in target failure episode 4, and it keeps rotating afterwards.

So the posture drift is the hand tilting under the lever's reaction moment, which the halved servo stiffness resists only half as well.

The cause-level fix is to make the policy act about 1.4–2 times more strongly on the arm joints, compensating the lower kp. Its known risk is that the 2-step latency loop becomes unstable. To size this, I am rebuilding the linearized closed-loop model from earlier runs, since kernel state may have been lost. It combines the policy's input-output sensitivity (finite differences), an end-effector Jacobian fitted to the recorded data, and the identified servo (train: kp 45, kd 13.7, no delay; target: kp 25, kd 10, 2-step delay). The model must first reproduce my earlier numbers: a period-about-2.5 mode with modulus about 0.79 in training and a period-about-9 mode with modulus about 0.90 in target.

```python
from scipy.linalg import expm
print('NORM keys', list(NORM.keys()) if hasattr(NORM,'keys') else type(NORM))
Wo = {k: load_original(k) for k in NAMES}
def raw_act(Wd, obs):
    x = normalize(obs)
    h0 = np.tanh(x @ Wd['W0'].T + Wd['b0']); h1 = np.tanh(h0 @ Wd['W1'].T + Wd['b1'])
    return h1 @ Wd['W2'].T + Wd['b2']
_t = O_tr[0, 100:105]
print('raw vs policy_act check', np.abs(np.clip(raw_act(Wo,_t),-1,1) - policy_act(Wo,_t)).max())
sig = np.sqrt(NORM['obs_var'] + NORM['epsilon'])
# observation Jacobians from data (kinematics only): d[eef_pos, eef_quat, eef_quat_site]/dq, fitted per phase on pooled data
def fit_J(phase):
    X=[]; Y=[]
    for O in (O_tr, O_tg):
        hq = O[:,:-1,13]
        m = (hq<0.02) if phase=='reach' else ((hq>0.05)&(hq<1.13))
        dq = (O[:,1:,14:21]-O[:,:-1,14:21])[m]; dy = (O[:,1:,49:60]-O[:,:-1,49:60])[m]
        X.append(dq); Y.append(dy)
    X=np.concatenate(X); Y=np.concatenate(Y)
    J, *_ = np.linalg.lstsq(X, Y, rcond=None)
    r2 = 1 - ((Y - X@J)**2).sum(0)/((Y-Y.mean(0))**2).sum(0)
    return J.T, r2   # (11,7)
JK = {}
for ph in ('reach','turn'):
    JK[ph], r2 = fit_J(ph); print(ph, 'kinematic fit R2', np.round(r2,3))
def plant(kp, kd, T=0.05):
    A = np.array([[0,1],[-kp,-kd]]); B = np.array([[0],[kp]])
    M = np.zeros((3,3)); M[:2,:2]=A; M[:2,2:]=B
    E = expm(M*T); return E[:2,:2], E[:2,2]
def obs_grad(Wd, o, h=0.05):
    base = raw_act(Wd, o[None])[0]
    P = np.repeat(o[None], 64, 0); P[np.arange(64), np.arange(64)] += h*sig
    G = (raw_act(Wd, P) - base[None]).T / (h*sig)[None]    # (8,64) raw sensitivities
    G = G * (np.abs(base) < 1)[:, None]                      # saturated outputs have zero gain
    return G[:7]
def closed_loop_eigs(Wd, o, phase, kp, kd, d, out_scale=None):
    G = obs_grad(Wd, o)
    if out_scale is not None: G = G * out_scale[:, None]
    q = o[14:21]; Jk = JK[phase]
    Gq = G[:,14:21] + G[:,21:28]@np.diag(-np.sin(q)) + G[:,28:35]@np.diag(np.cos(q)) \
         + G[:,49:52]@Jk[0:3] - G[:,10:13]@Jk[0:3] - G[:,7:10]@Jk[0:3] + G[:,52:56]@Jk[3:7] + G[:,56:60]@Jk[7:11]
    Gv = G[:,35:42]; Ga = G[:,42:49]
    Phi, Gam = plant(kp, kd)
    n = 21 + 7*d
    def step(z):
        qq, vv, aa = z[:7], z[7:14], z[14:21]; pend = z[21:].reshape(d,7) if d>0 else None
        a = Gq@qq + Gv@vv + Ga@aa
        a_app = a if d==0 else pend[-1]
        u = qq + 0.05*a_app
        qn = Phi[0,0]*qq + Phi[0,1]*vv + Gam[0]*u; vn = Phi[1,0]*qq + Phi[1,1]*vv + Gam[1]*u
        an = kp*(u - qn) - kd*vn
        zn = np.concatenate([qn, vn, an] + ([np.concatenate([a[None], pend[:-1]]).ravel()] if d>0 else []))
        return zn
    M = np.stack([step(e) for e in np.eye(n)], 1)
    lam = np.linalg.eigvals(M)
    per = np.where(np.abs(np.angle(lam))>1e-6, 2*np.pi/np.abs(np.angle(lam)), np.inf)
    fast = per < 20
    k = np.argmax(np.where(fast, np.abs(lam), -1))
    return np.abs(lam[k]), per[k], np.abs(lam).max()
def sample_states(O, eps, phase, n_per=8, seed=0):
    rng = np.random.default_rng(seed); out=[]
    for e in eps:
        hq = O[e,:,13]
        m = np.where((hq<0.02)&(np.arange(500)>15)&(np.linalg.norm(O[e,:,10:13],axis=1)>0.03))[0] if phase=='reach' else np.where((hq>0.3)&(hq<1.1))[0]
        if len(m): out.append(O[e, rng.choice(m, min(n_per,len(m)), replace=False)])
    return np.concatenate(out)
ST = {('turn','tr'): sample_states(O_tr, [e for e in range(40) if S_tr[e]], 'turn'),
      ('turn','tg'): sample_states(O_tg, [e for e in range(20) if e!=9], 'turn'),
      ('reach','tr'): sample_states(O_tr, [e for e in range(40) if S_tr[e]], 'reach'),
      ('reach','tg'): sample_states(O_tg, [e for e in range(20) if e!=9], 'reach')}
PL = {'tr': (45, 13.7, 0), 'tg': (25, 10.0, 2)}
for (ph, env), S in ST.items():
    kp, kd, d = PL[env]
    r = np.array([closed_loop_eigs(Wo, o, ph, kp, kd, d) for o in S])
    print(f'{ph:5s} {env}: n={len(S)} fast|lam| med {np.median(r[:,0]):.3f} p90 {np.percentile(r[:,0],90):.3f}  period med {np.median(r[:,1]):.1f}  max|lam| med {np.median(r[:,2]):.3f}')
```
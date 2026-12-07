HYPOTHESIS: The only target difference is the corrupted carton-position observation (constant world bias b ≈ (+1.49, +1.50, 0) cm plus about 3 mm white noise, in milk_pos and milk_to_eef_pos). Mainly through the milk_to_eef_pos pathway, it makes the policy aim the grasp 2.1 cm off the real carton.

The arm and gripper dynamics are identical in both environments: a linear one-step model fitted on training data predicts target joint and finger motion with the same residual. The carton orientation fields carry no added noise. So the fix should undo the bias at the input. For milk_pos the bias is a constant in normalised space and can be removed exactly through b0. For milk_to_eef_pos the bias is R_t^T b, which depends on gripper orientation. I'll compare two corrections:
- (A) a constant correction, using R^T b at the nominal grasp orientation;
- (B) a first-order Taylor expansion of R(q)^T b in the eef_quat inputs around that orientation, folded into W0's eef_quat columns. This is an analytic geometric derivation, not a fit.

First I'll measure, in metres, how well each approximation reproduces the true gripper-frame bias over training states, separately for the pre-grasp and post-grasp phases. I'll also check that the quaternion sign is consistent, which a linear model in q requires.

```python
Q = Otr[...,F['eef_quat']].reshape(-1,4)
print('quat sign: frac qx>0', (Q[:,0]>0).mean(), 'target', (o_tg[...,F['eef_quat']].reshape(-1,4)[:,0]>0).mean(), 'min qx', Q[:,0].min())
def Rtb(q, b):  # R(q)^T b, homogeneous quadratic form valid for any q (exact rotation for unit q)
    q = np.atleast_2d(q); x,y,z,w = q.T
    R = np.stack([
        np.stack([1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],-1),
        np.stack([2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],-1),
        np.stack([2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)],-1)],-2)
    return np.einsum('nji,j->ni', R, b)
print('check vs scipy', np.abs(Rtb(Q[:5],bvec) - Rot.from_quat(Q[:5]).inv().apply(bvec)).max())
# nominal orientation: mean (sign-consistent) eef_quat at train grasp onsets, normalised
qg = np.array([Otr[e,fg[e],F['eef_quat']] for e in range(100) if fg[e]>0])
q0 = qg.mean(0); q0/=np.linalg.norm(q0)
print('q0', q0.round(4), 'c0=R0^T b', Rtb(q0,bvec).round(4))
# analytic Jacobian of quadratic form f(q)=R(q)^T b at q0 using the homogeneous form: f(q)=q^T M_i q -> J = 2 M q0
# build M_i via polarization numerically from the exact quadratic function (finite differences exact for quadratics)
def quad_M(b):
    E = np.eye(4); M = np.zeros((3,4,4))
    def fq(q):  # homogeneous version: replace '1' by |q|^2
        x,y,z,w=q; n=x*x+y*y+z*z+w*w
        R = np.array([[n-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],[2*(x*y+z*w), n-2*(x*x+z*z), 2*(y*z-x*w)],[2*(x*z-y*w), 2*(y*z+x*w), n-2*(x*x+y*y)]])
        return R.T@b
    for i in range(4):
        for j in range(4):
            M[:,i,j] = 0.5*(fq(E[i]+E[j]) - fq(E[i]) - fq(E[j]))
    return M, fq
M, fq = quad_M(bvec)
J = 2*np.einsum('kij,j->ki', M, q0)        # 3x4
c0 = fq(q0)
lin = lambda q: c0 + (q - q0)@J.T
true_f = Rtb(Q, bvec)
pre_f = pre.reshape(-1)
for nm, approx in [('const', np.broadcast_to(c0,true_f.shape)), ('linear', lin(Q))]:
    err = np.linalg.norm(approx-true_f,axis=1)
    print(nm, 'error (m) pre-grasp median/90%/max', np.percentile(err[pre_f],[50,90,100]).round(4), ' post', np.percentile(err[~pre_f],[50,90,100]).round(4))
# error near grasp: steps within 20 before grasp onset
near = np.zeros_like(pre)
for e in range(100):
    if fg[e]>0: near[e, max(0,fg[e]-20):fg[e]+1]=True
near_f = near.reshape(-1)
for nm, approx in [('const', np.broadcast_to(c0,true_f.shape)), ('linear', lin(Q))]:
    err = np.linalg.norm(approx-true_f,axis=1)
    print(nm, 'error near grasp median/90%/max', np.percentile(err[near_f],[50,90,100]).round(4))
```
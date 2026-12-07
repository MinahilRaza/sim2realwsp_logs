HYPOTHESIS: The target carton is about 3.8 cm shorter (same width and floor). The policy's vertical approach and grip height are essentially fixed in absolute terms (plunge plus close at hand z ≈ 0.92-0.94, learned on a carton whose top is always at 0.962), so on the shorter carton (top ≈ 0.924) the fingers often close on its tapered top. The weak gable pinch registers as contact, the policy lifts, and the carton is dropped.

The time series show a fixed motor programme. A slow approach (-0.7 mm/step down) runs identically in both environments; at the same step in both (seed 1: step 91; seed 0: step ~70) the policy starts a fast downward "plunge" and closes 3-6 steps later. In training the hand then stops at ~0.93 because the fingers clamp the carton body. In the target successes (seeds 0, 8), the hand kept descending because the fingers closed on nothing, and the policy's own retry reflex (gripper output dropping to -2.4 / -0.3) reopened and re-closed lower at z ≈ 0.89. In the failures the fingers caught the gable, so there was no retry. So the relevant computation is how the policy sets plunge depth and close timing, which the carton-relative inputs hardly affect. Next I'll test which inputs carry the "hand height" the policy acts on. On approach and plunge samples I'll apply consistent counterfactuals: (a) eef_pos z alone, (b) joint configuration moved via 6-D IK so the hand sits δ higher with the same orientation (joint_pos/cos/sin updated), (c) (b) plus eef_pos and relative carton position updated consistently. I'll then measure the change in intended vertical motion and gripper output. A strong response to (b)/(c) means the depth is set by the arm's configuration, and a hand-height re-referencing fix needs to act through those channels.

```python
from scipy.spatial.transform import Rotation as Rr
def fk_full(q):
    T = panda_fk(q); p = T[:,:3,3]+L*T[:,:3,2]+base; return p, T[:,:3,:3]
def jac6(q, h=1e-5):
    N=q.shape[0]; J=np.zeros((N,6,7))
    p0,R0 = fk_full(q)
    for k in range(7):
        dq=np.zeros(7); dq[k]=h
        p1,R1 = fk_full(q+dq)
        J[:,:3,k]=(p1-p0)/h
        dR = np.einsum('nij,nkj->nik', R1, R0)  # R1 R0^T
        J[:,3:,k]=Rr.from_matrix(dR).as_rotvec()/h
    return J
def hand_shift_obs(obs, dzw, mode):
    o = obs.copy()
    if mode in ('eef','full'):
        o[:,O['eef_pos'].start+2] += dzw
    if mode in ('joint','full'):
        q = o[:,O['joint_pos']]
        J = jac6(q)
        tw = np.zeros((len(q),6)); tw[:,2]=dzw
        dq = np.einsum('nij,nj->ni', np.linalg.pinv(J), tw)
        qn = q+dq
        o[:,O['joint_pos']]=qn; o[:,O['joint_pos_cos']]=np.cos(qn); o[:,O['joint_pos_sin']]=np.sin(qn)
    if mode=='full':
        R = Rr.from_quat(o[:,O['eef_quat']]).as_matrix()
        o[:,O['milk_to_eef_pos']] -= np.einsum('nji,j->ni', R, np.array([0,0,dzw]))
    return o
# samples: training and target, steps close-12 .. close (approach end + plunge)
def window(ob, ec, a=-12, b=0):
    return np.concatenate([ob[e, t+a:t+b+1] for e,t in ec if t+a>=0])
Wt_tr = window(otr, ec_tr); Wt_tg = window(otg, ec_tg)
for name,X in [('train',Wt_tr),('target',Wt_tg)]:
    a0,dp0 = intended(X); g0 = preout(X)[:,7]
    for mode in ['eef','joint','full']:
        for d in [-0.02, 0.02, 0.04]:
            Xs = hand_shift_obs(X,d,mode)
            a1,dp1 = intended(Xs); g1 = preout(Xs)[:,7]
            print(name, mode, d, 'd dpz mm %.2f'%(1000*np.mean(dp1[:,2]-dp0[:,2])), 'd g_pre %.3f'%np.mean(g1-g0), '|da| %.3f'%np.abs(a1-a0)[:,:7].mean())
```
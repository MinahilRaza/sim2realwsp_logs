HYPOTHESIS: The target corrupts the carton-position sensor with a constant world-frame bias b = (0.015, 0.015, 0) m plus about 3 mm white noise. The policy follows the perceived carton position, so it brings the hand about 1–2 cm off the real carton (mainly through the m2e input) and grasps late or not at all. An orientation-aware first-layer correction (Fix B) removes almost all of this.

At the moment the hand descends to grasp height, target hands sit on average +0.0095 m (x) and +0.0175 m (y) further from the true carton than in the matched training episodes. That is the direction and roughly the size of the bias, so the mechanism is confirmed. Now I will test robustness of Fix A and Fix B. First, Taylor-approximation error on the orientations that occur in the target rollouts, including the odd states after failed grasps. Second, action errors in the grasp-critical window (±15 steps around the training grasp onset). Third, sensitivity to the choice of reference orientation q0 and to a ±20% error in the bias size. Fourth, how often the corrected policy's gripper command has a different sign from the clean policy's within that window. Fix B is robust if the grasp-window errors stay near the noise floor, are insensitive to q0, and the sign agreement stays near 100%.

```python
# (a) Taylor error on target orientations
Qtg = tgo[:,:,52:56].reshape(-1,4)
Et = Rot.from_quat(Qtg).inv().apply(np.broadcast_to(b_true,(len(Qtg),3)))
EtB = f0 + (Qtg-q0)@J0.T
print('target-states Taylor RMS err', np.sqrt(((Et-EtB)**2).mean(0)).round(4), 'max', np.abs(Et-EtB).max(0).round(4), ' const RMS', np.sqrt(((Et-f0)**2).mean(0)).round(4))
# (b) grasp-critical window
T = np.arange(500)[None,:]
win = (fg[:,None]>=0) & (np.abs(T - fg[:,None])<=15)
def windev(A):
    d=np.abs(A-A_clean); return d[win][:,:7].mean(), d[win][:,7].mean()
def signagree(A):
    return (np.sign(A[win][:,7])==np.sign(A_clean[win][:,7])).mean()
print('none window bias', np.round(windev(act(Wbase,Otr_bias)),3), 'sign agree', signagree(act(Wbase,Otr_bias)).round(4))
for kind in ['A','B']:
    Ab = act(results[kind],Otr_bias); Abn = act(results[kind],Otr_bn)
    print(kind,'window bias', np.round(windev(Ab),3), 'bias+noise', np.round(windev(Abn),3), 'sign agree bias', signagree(Ab).round(4), 'b+n', signagree(Abn).round(4))
print('noise-only original window', np.round(windev(act(Wbase, corrupt(Otr,bias=np.zeros(3),noise=0.0031,rng=np.random.default_rng(1)))),3))
# (c) sensitivity to q0 and bias size
q_home = Otr[:,0,52:56].mean(0); q_home/=np.linalg.norm(q_home)
q_pre = Q[pre_f].mean(0); q_pre/=np.linalg.norm(q_pre)
for nm_,qr in [('q_home',q_home),('q_pre',q_pre)]:
    Wq = Wwith(*make_edit('B', q_ref=qr))
    print('B with', nm_, qr.round(3), 'window bias', np.round(windev(act(Wq,Otr_bias)),3), 'pre', phase_dev(act(Wq,Otr_bias),A_clean))
for sc in [0.8,1.2]:
    Os = corrupt(Otr, bias=b_est*sc)
    print('true bias x',sc,'-> B window', np.round(windev(act(results['B'],Os)),3), ' none', np.round(windev(act(Wbase,Os)),3))
```
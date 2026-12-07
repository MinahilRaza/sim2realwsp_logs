HYPOTHESIS: the policy uses low joint velocity as its "arrived" cue to close the gripper and as a derivative term for the arm; in the target the arm's velocity response to the same commands is only ≈0.62× (2-step dead time, half stiffness), so the cue fires while the hand is still high and the arm–gripper coordination breaks.

The fitted plant models (correlation 0.93–1.0 with recorded velocities) say the target produces 0.59–0.70× (mean 0.625) the training velocity for identical action sequences — this gives a physically derived compensation factor of 1/0.625 ≈ 1.6 for the velocity inputs. I will now compute the analogous ratio for joint accelerations, then build candidate edit A: scale the W0 columns for joint_vel by 1.6 (with the bias correction so that it is a rescaling of the raw velocity, not of the normalised deviation) and run the offline checks: (1) on target observations, the edited gripper command should be "open" while the hand is > 7 cm above the carton centre and still "close" near grasp height (dz ≈ 5–6 cm, centred); (2) on training observations the edited actions should agree with the original where the original policy succeeded, especially the gripper timing.

```python
# acceleration ratio for same action sequences (finite-difference of simulated v)
ra=[]
for e in range(0,100,5):
    a = tr['actions'][e,:,:7]; v1=sim_v(ir_tr,a); v2=sim_v(ir_tg,a)
    ra.append(np.abs(np.diff(v2,axis=0)).mean(0)/np.abs(np.diff(v1,axis=0)).mean(0))
print('acc ratio target/train per joint', np.round(np.mean(ra,0),3), 'avg', np.round(np.mean(ra),3))
print('mu joint_vel', np.round(mu[35:42],4), 'mu joint_acc', np.round(mu[42:49],3))
# recorded acc: how is joint_acc related to diff of joint_vel? check
e=0; dv = (jv_tr[e,1:]-jv_tr[e,:-1])/0.05; acc = tr['obs'][e,1:,42:49]
print('corr recorded acc vs dv/dt (train ep0):', np.round([np.corrcoef(dv[:,j],acc[:,j])[0,1] for j in range(7)],2), 'ratio std', np.round(acc.std(0)/dv.std(0),2))
def make_edit(sv=1.0, sa=1.0):
    W0 = load_original('W0').copy(); b0 = load_original('b0').copy()
    for s_, sl in [(sv, slice(35,42)), (sa, slice(42,49))]:
        if s_!=1.0:
            # x' = (s*v - mu)/sig = s*x + (s-1)*mu/sig
            b0 += W0[:, sl] @ ((s_-1)*mu[sl]/sig[sl])
            W0[:, sl] *= s_
    Wn = dict(W); Wn['W0']=W0; Wn['b0']=b0
    return Wn
def gripper_vs_height(Wn, env, E, label):
    # bins of dz (hand above carton centre) before first grasp; mean gripper command
    bins=[0.04,0.055,0.07,0.09,0.12,0.2]; acc_cmd={i:[] for i in range(len(bins)-1)}
    for e in range(E):
        o=env['obs'][e]; tgp=env['phase_first_step'][e,1]; T = tgp if tgp>0 else 500
        dz = o[:T,51]-o[:T,9]; dxy=np.linalg.norm(o[:T,49:51]-o[:T,7:9],axis=1)
        a = policy_act(Wn, o[:T])[:,7]
        for i in range(len(bins)-1):
            m=(dz>=bins[i])&(dz<bins[i+1])&(dxy<0.03)
            if m.any(): acc_cmd[i].append(a[m])
    print(label, ' '.join(f'dz[{bins[i]:.3f},{bins[i+1]:.3f}): {np.mean(np.concatenate(acc_cmd[i])):+.2f} (n={sum(len(c) for c in acc_cmd[i])})' for i in range(len(bins)-1) if acc_cmd[i]))
for sv in [1.0,1.3,1.6,2.0]:
    Wn = make_edit(sv)
    gripper_vs_height(Wn, tg, 20, f'TARGET sv={sv}')
    gripper_vs_height(Wn, tr, 100, f'TRAIN  sv={sv}')
```
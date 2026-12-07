HYPOTHESIS: The target arm servo is delayed by 2 steps and about half as stiff. This mainly breaks the approach: the policy reads the smaller joint velocities as "arrived", so the gripper closes early and the delayed feedback makes it oscillate, and the fingers arrive narrower than the carton. A secondary effect is a slower carry, so a carton released at the usual place carries less far into its compartment.

The release analysis shows the policy releases by position. Training releases at x ≈ 0.08, y ≈ 0.07, about 10 cm up, moving at about (-5.5, +9.1) mm/step, and the carton lands near (0.00, 0.17). Target releases mostly happen at similar positions but at about 0.7× the speed, so the cartons land closer to the divider, around x 0.02-0.07. Only 2-3 of the 20 target failures (episodes 5, 13, 19) are release failures. Six involve the approach and grasp: topples or no grasp in 1, 2, 10, 16 and 18, and a grasp that slipped in 9. So the approach remains the priority. The 30-step probe cannot show the state of the hand when it reaches the carton. I'll extend it into an "arrival probe": start early (step 10), roll up to 150 steps, and stop when the grip site first comes within 9 cm above the carton centre (fingers at the carton top), with the hand within 4 cm laterally. At that point I'll record the finger opening, the lateral offset and the arrival step. The kinematic map is fitted on the pre-grasp segments of both recordings of the same initial state, with joint positions plus their cos/sin as features. First I'll validate it with the original policy against the recorded arrivals in each environment.

```python
def arrival_from_record(obs, pf, E):
    out=[]
    for e in range(E):
        rel = obs[e,:,49:52]-obs[e,:,7:10]; hz = rel[:,2]; hxy = np.linalg.norm(rel[:,:2],axis=1)
        end = pf[e,1] if pf[e,1]>=0 else 500
        c = np.c_[tilt(obs[e:e+1])[0] < 0.9]
        idx = [t for t in range(5,end) if hz[t] < 0.09 and hxy[t] < 0.04]
        if idx: t=idx[0]; out.append((e, t, (obs[e,t,60]-obs[e,t,61])*1000, hxy[t]*100))
        else: out.append((e, -1, np.nan, np.nan))
    return np.array(out)
ar_tr = arrival_from_record(obs_tr, tr['phase_first_step'], 20); ar_tg = arrival_from_record(obs_tg, tg['phase_first_step'], 20)
print('recorded arrival (ep, step, opening mm, lateral cm) TRAIN:\n', ar_tr.round(1).T)
print('TARGET:\n', ar_tg.round(1).T)
def kin_map_global(e, lam=1e-4):
    Qs=[]; Ys=[]; Qms=[]; Yls=[]
    for obs, pf in [(obs_tr, tr['phase_first_step']), (obs_tg, tg['phase_first_step'])]:
        end = pf[e,1] if pf[e,1]>=0 else 500
        tipped = np.where(tilt(obs[e:e+1])[0] < 0.95)[0]; end = min(end, tipped[0] if len(tipped) else 500)
        q = obs[e, 1:end, jp]; qm = obs[e, 0:end-1, jp]
        Qs.append(np.c_[np.ones(len(q)), q, np.cos(q), np.sin(q)]); Ys.append(obs[e,1:end][:, KIN])
        Qms.append(np.c_[np.ones(len(qm)), qm, np.cos(qm), np.sin(qm)]); Yls.append(obs[e,1:end][:, LAG])
    Q = np.vstack(Qs); Y = np.vstack(Ys); Qm = np.vstack(Qms); Yl = np.vstack(Yls)
    R = lam*np.eye(Q.shape[1]); R[0,0] = 0
    Lk = np.linalg.solve(Q.T@Q+R, Q.T@Y); Ll = np.linalg.solve(Qm.T@Qm+R, Qm.T@Yl)
    rk = Y - Q@Lk; rl = Yl - Qm@Ll
    return Lk, Ll, np.abs(rk[:, :3]).max(), np.abs(rl[:, :3]).max()
KM = {e: kin_map_global(e) for e in range(20)}
print('kin map max abs err eef_pos (m), milk_to_eef_pos (m):', np.round([KM[e][2] for e in range(20)],4), np.round([KM[e][3] for e in range(20)],4))
```
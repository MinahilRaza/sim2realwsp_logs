HYPOTHESIS: The target delays each action by 2 control steps (with about 0.7× joint response), so the policy keeps correcting errors its two pending actions are already fixing. It overshoots and rings at 1.5–2.5 Hz in its high-gain directions, which misplaces the fingers and leaks into the gripper decision, giving early, high or off-centre grasps.

Run 61 shows the anticipation map is essentially a property of the policy rather than of particular states. Per-episode maps vary by sd 0.01–0.02 across 15 training episodes and 20 target episodes. The diagonal-only version damps the approach mode less (0.927 vs 0.907) and leaks more into the gripper (3.13 vs 2.70), so the full map is preferred. I'm saving it now as candidate 1, after the offline check in run 60 (direction cosine ≥ 0.993, gripper unchanged, hold saturation 13.6% → 8.0%). I'm also checking a more complete version of the same idea. When a[t] is finally applied at t+2, the arm also has the velocity the two pending actions will have built by then (P_v ≈ 0.12 rad/s per unit, from the target ARX), and the policy's velocity feedback K_v would react to it. Including that gives the map (I − K_q·P − K_v·P_v)⁻¹, still a pure output map that adds no high-frequency gain on measured velocity. If this variant damps the target modes clearly better without slowing the slow mode much or harming the training loop, it becomes the stronger candidate; if it over-reduces gain (slow mode much slower, or new low-frequency modes), candidate 1 stays.

```python
import shutil, os
save_edit('W2', W2c); save_edit('b2', b2c)
os.makedirs('/work/best_1',exist_ok=True)
for f in os.listdir('/work/edited'): shutil.copy(os.path.join('/work/edited',f),'/work/best_1/')
print("saved candidate 1; edited:",edited())
def pending_vel(m):
    al,be,_=m; na=len(al); nb=len(be)
    T=20; v=np.zeros(T); a=np.zeros(T); t0=10; a[t0-2]=1; a[t0-1]=1
    for t in range(6,T-1):
        v[t+1]=sum(al[i]*v[t-i] for i in range(na))+sum(be[L]*a[t-L] for L in range(nb))
    return v[t0+2], v[t0+1]
PV=np.array([pending_vel(mtg[j]) for j in range(7)])
Pv=PV[:,0]; print("pending velocity at t+2 per unit action:",np.round(Pv,3))
Kv_avg=0.5*(Kpre[1][:7]+Khold[1][:7]); Ka_avg=0.5*(Kpre[2][:7]+Khold[2][:7])
# predicted acc at t+2 from pending (acc = c1 v[t+2] + c2 v[t+1])
Pa=cacc[0]*PV[:,0]+cacc[1]*PV[:,1]
Mv=np.linalg.inv(np.eye(7)-Kq_avg@np.diag(P)-Kv_avg@np.diag(Pv)-Ka_avg@np.diag(Pa))
print("V2 map diag",np.round(np.diag(Mv),3)," eig",np.round(np.sort(np.abs(np.linalg.eigvals(Mv))),3))
for ph,K in [('pre',Kpre),('hold',Khold)]:
    print(f"V2 {ph}: train: {modes_with_map(K,mtr,Mv)} | target: {modes_with_map(K,mtg,Mv)}")
open('/work/notes.md','a').write("""
- SAVED candidate 1 (run 61, copy in /work/best_1): W2[:7]=M@W2orig[:7], b2[:7]=M@b2orig[:7], M=(I-Kq_avg diag(P))^-1, P=pending disp from target ARX (~0.0045 rad/unit), Kq_avg=avg of pre/hold policy Jacobians. Map diag .82 .96 .76 .92 .85 .89 .80; per-episode sd .01-.02. Offline: action cos .994, gripper unchanged, hold sat 13.6->8.0% (target), 5.8->2.4% (train).
""")
```
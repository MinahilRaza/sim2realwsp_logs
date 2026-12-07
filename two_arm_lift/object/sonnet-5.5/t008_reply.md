HYPOTHESIS: the target pot is larger (rim and handles 2.8 cm higher, handles 1.4 cm farther out). In failing episodes the grippers hover open 2-3 cm above the handle bar. It is still open whether the arm is blocked by contact or the policy stops commanding descent.

The FK model reproduces the recorded grip-site positions to below 0.4 mm for both arms (base yaw ±90°, grip-site offset 9.6 cm beyond the flange). So I can translate actions into commanded Cartesian displacements. I'll compute the commanded displacement FK(q + 0.05·a) - FK(q) per step and compare it with the actual displacement. I'll do this for the stall phase (steps 25-150) of failing target episodes and for the approach/grasp phase of matched training episodes. If the commanded displacement points down (negative z) while the actual displacement is about 0, the arm is physically blocked. If the commanded displacement itself is near zero or horizontal, the policy chooses to hover, and I need to find out why from its inputs.

```python
def fk_world(q,P):
    yaw,tx,ty,tz,off=P
    T=fk_flange(q); Rz=np.array([[np.cos(yaw),-np.sin(yaw),0],[np.sin(yaw),np.cos(yaw),0],[0,0,1]])
    return (T[...,:3,3]+T[...,:3,2]*off)@Rz.T+np.array([tx,ty,tz])
def cmd_disp(O,A,r):
    q = O[...,19:26] if r==0 else O[...,69:76]; a = A[...,0:7] if r==0 else A[...,8:15]
    P = P0 if r==0 else P1
    return fk_world(q+0.05*a,P)-fk_world(q,P)
fails=[e for e in range(20) if not tg['success'][e]]
for e in fails[:6]:
    s=int(seeds_tg[e]); i=idx[s]
    for r in (0,1):
        cd=cmd_disp(O_tg[e,:-1],A_tg[e,:-1],r); eef=O_tg[e,:,54:57] if r==0 else O_tg[e,:,104:107]
        ad=eef[1:]-eef[:-1]
        cdt=cmd_disp(O_tr[i,:-1],A_tr[i,:-1],r)
        print(s,'r',r,'TG cmd[25:150] mean',cd[25:150].mean(0).round(4),'actual',ad[25:150].mean(0).round(4),
              '| TR cmd[10:30]',cdt[10:30].mean(0).round(4))
```
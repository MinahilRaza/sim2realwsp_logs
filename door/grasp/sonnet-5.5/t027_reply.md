HYPOTHESIS: the finger dependence is distributed over many first-layer units (64 units change by more than 0.1), so there is no small circuit to edit for the end phase. The robust lever is the arm's push strength. Separately, the stalls are the largest failure source in both environments, so I want to understand how they start.

I'll compare reach-phase trajectories of stalled episodes and successful ones: hand–handle offsets, finger widths, and arm actions in 5-step increments after first reach (d < 0.06). The goal is to see where the stalled episodes first stop making progress and which action component fails to push through.

```python
np.set_printoptions(linewidth=250, precision=3, suppress=True)
stall_tr=[9,11,34,49,56,78]; stall_tg=[5,14]
succ_tr=[i for i in range(100) if i not in stall_tr and R_tr.t[i]>0]
def seg(O,A,i,t0,n=14,step=4):
    ts=t0+np.arange(0,n*step,step)
    return ts, O[i,ts,10:13], O[i,ts,60:62], A[i,ts]
t0s={i:int(R_tr.t[i]) for i in range(100)}
# average successful trajectory aligned at reach
def avg_succ(field_fn, n=14, step=4):
    arr=[]
    for i in succ_tr:
        t0=t0s[i]; ts=t0+np.arange(0,n*step,step)
        if ts[-1]<500: arr.append(field_fn(i,ts))
    return np.mean(arr,0), np.std(arr,0)
n,step=14,4
print("t since reach:",np.arange(0,n*step,step))
for nm,fn in [('h2e_x',lambda i,ts:O_tr[i,ts,10]),('h2e_y',lambda i,ts:O_tr[i,ts,11]),('h2e_z',lambda i,ts:O_tr[i,ts,12]),('q1',lambda i,ts:O_tr[i,ts,60]),('q2',lambda i,ts:O_tr[i,ts,61]),('a7',lambda i,ts:A_tr[i,ts,7]),('|a|',lambda i,ts:np.linalg.norm(A_tr[i,ts,:7],axis=1))]:
    m,s=avg_succ(fn); print(f"succ mean {nm:5s}",m.round(3)); print(f"succ sd   {nm:5s}",s.round(3))
    for i in [34,49,9]:
        t0=t0s[i]; ts=t0+np.arange(0,n*step,step); 
        vals={'h2e_x':O_tr[i,ts,10],'h2e_y':O_tr[i,ts,11],'h2e_z':O_tr[i,ts,12],'q1':O_tr[i,ts,60],'q2':O_tr[i,ts,61],'a7':A_tr[i,ts,7],'|a|':np.linalg.norm(A_tr[i,ts,:7],axis=1)}[nm]
        print(f"  stall ep{i:3d} {nm:5s}",vals.round(3))
```
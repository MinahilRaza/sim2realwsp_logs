HYPOTHESIS: unchanged (the gripper command is still unsaturated at load onset), but I now need a test that could refute it. The earlier c-bins mixed windows and used speed 0.2, and in training higher c did not mean fewer slips (0.0, 0.025, 0.077), which is a warning sign.

If the gripper command at load onset really mattered, target episodes in which c happened to be near 1 at the turn-complete moment (by chance) should slip less than those with low c. I'll test this directly with the calibrated speed 0.15, using c at t_h and the minimum of c over t_h..t_h+15, against the finger yield (q1 at t_h+20..40 minus q1 at t_h) in target and training.

```python
C15_tr=np.array([integrator(A_tr[i,:,7],0.15) for i in range(100)]); C15_tg=np.array([integrator(A_tg[i,:,7],0.15) for i in range(20)])
def load_feats(O,C,S,eps):
    rows=[]
    for i in eps:
        t=S[i,1]
        if t<5 or t+45>=500: continue
        rows.append((i,C[i,t],C[i,t:t+15].min(),C[i,t:t+15].mean(),O[i,t,60],O[i,t+20:t+40,60].mean()-O[i,t,60],O[i,t+20:t+40,60].max()))
    return pd.DataFrame(rows,columns=['ep','c_t','c_min15','c_mean15','q1_t','dq1_20_40','q1max'])
L_tr=load_feats(O_tr,C15_tr,S_tr,range(100)); L_tg=load_feats(O_tg,C15_tg,S_tg,range(20))
for nm,L in [('train',L_tr),('target',L_tg)]:
    print(nm,"n",len(L),"corr(c_mean15, dq1):",np.corrcoef(L.c_mean15,L.dq1_20_40)[0,1].round(3)," corr(c_min15,dq1):",np.corrcoef(L.c_min15,L.dq1_20_40)[0,1].round(3)," corr(c_t,dq1):",np.corrcoef(L.c_t,L.dq1_20_40)[0,1].round(3))
    L['cbin']=pd.cut(L.c_mean15,[-1.01,0.2,0.5,0.8,0.95,1.01])
    print(L.groupby('cbin',observed=True).agg(n=('ep','size'),dq1=('dq1_20_40','mean'),q1max=('q1max','mean')).round(4))
print(L_tg.sort_values('c_mean15').round(3).to_string())
```
HYPOTHESIS: unchanged. Amplifying four turned-lever units' output weights to a7 by about 3× gives the intended +0.4 in the turned phase (0.56 → 0.96; the 1.45–1.54 bin goes 0.22 → 0.64). The price is that a7 gets about 0.1 to 0.17 more negative in the 0.3–1.3 turning bins, because their off-state contribution is also scaled up.

A larger set of such units with a smaller scale factor should reduce the side effect. I'll sweep the selection threshold (off-state magnitude) and compare the on-state gain with the off-state shift per bin, then choose the set that keeps the turning bins closest to unchanged. I'll also check the first-layer origin of the turned-lever response (input weight on handle_qpos), to make sure these units really read the lever angle rather than something else.

```python
res=[]
for off_thr in [0.025,0.03,0.04,0.05,0.06]:
    for jmin in [0.02,0.03]:
        S=np.where((off_max<off_thr)&(jump>jmin)&(W2[7]*(cb[6])>0))[0]   # on-state positive contribution only
        on=cb[6,S].sum(); 
        if on<=0: continue
        a=1+0.40/on
        off_shift=(a-1)*cb[0:5][:,S].sum(1)
        res.append((off_thr,jmin,len(S),on,a,*off_shift))
print(pd.DataFrame(res,columns=['off_thr','jmin','K','on_sum','alpha','d_b0','d_b1','d_b2','d_b3','d_b4']).round(3).to_string())
# Which input drives candidate units? decompose via h0 -> check partial dependence on handle_qpos: shift handle normalised input and see h1 change
S=np.where((off_max<0.05)&(jump>0.02)&(W2[7]*(cb[6])>0))[0]
print("chosen S (off<0.05,jump>0.02):",S.tolist())
Xn=((Oall-mean)/sd)
rows=[]
for nm,idx in [('handle_qpos',13),('hinge',6),('q1',60),('q2',61),('h2e_y',11)]:
    X2=Xn.copy(); X2[:,idx]+=0.5
    h0b=np.tanh(np.clip(X2,-10,10)@W0.T+b0); h1b=np.tanh(h0b@W1.T+b1)
    rows.append((nm,np.abs(h1b[:,S]-h1a[:,S]).mean()))
print(pd.DataFrame(rows,columns=['input shifted +0.5 sd','mean |dh1| over S']).round(4).to_string())
```
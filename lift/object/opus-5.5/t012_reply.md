HYPOTHESIS: The target cubes are larger and therefore heavier. During the hold the policy already pushes upward much harder than in training, yet the arm settles ~1 cm lower, so the extra load (not a misreading of the finger inputs) is what pulls the cube down to the 0.84 m threshold. On the approach, the larger cube also collides with the open fingers, and the contact triggers premature closing.

In the target hold states the policy's lift drive (joint actions projected on the eef-z Jacobian) is 0.088, versus 0.020 in training. So the network already "knows" it is too low and pushes up harder. The equilibrium is lower because the load is larger. Moving the finger readings to training-like values hardly changes the arm drive and slightly lowers the gripper command, so the gripper_qpos pathway is not the cause of the low hold. Next I will quantify the extra load: fit Δeef_z_{t+1} ≈ c·a_t + b·vz_t + c0 on training steps with the cube in hand, then compute the mean residual of target steps under this model. I will also check how the training residual varies with cube mass (half-size³) across the 100 episodes. A significantly negative target residual, larger than the training mass trend predicts for a 2.45 cm cube at the same density, would indicate the target cube is also denser, not just bigger.

```python
def lift_data(D,nE,half):
    X=[];Y=[];E=[]
    for e in range(nE):
        o=D['obs'][e]; a=D['actions'][e]; z=o[:,47]
        d=np.linalg.norm(o[:,7:10],axis=1)
        for t in range(1,499):
            if o[t,2]>0.83 and o[t+1,2]>0.83 and d[t]<0.03 and t>=90:
                X.append(np.r_[a[t,:7], z[t]-z[t-1], 1.0]); Y.append(z[t+1]-z[t]); E.append(e)
    return np.array(X),np.array(Y),np.array(E)
half_tr=tr['obs'][:,0,2]-0.81; half_tg=tg['obs'][:,0,2]-0.81
Xl,Yl,El=lift_data(tr,100,half_tr)
cl,*_=np.linalg.lstsq(Xl,Yl,rcond=None)
rl=Yl-Xl@cl
print('coef',cl.round(5),'R2',1-rl.var()/Yl.var())
Xlg,Ylg,Elg=lift_data(tg,20,half_tg)
rg=Ylg-Xlg@cl
print('train resid mean %.2e  target resid mean %.2e  (m/step)'%(rl.mean(),rg.mean()))
# per-episode residual vs mass
pe=pd.DataFrame({'e':El,'r':rl}).groupby('e').r.mean()
mass=(2*half_tr[pe.index])**3
print('corr resid vs mass (train)', np.corrcoef(pe.values,mass)[0,1])
sl_,ic_=np.polyfit(mass,pe.values,1); print('slope %.3e intercept %.3e'%(sl_,ic_))
mg=(2*half_tg)**3
print('predicted target resid at same density', (sl_*mg+ic_).mean())
peg=pd.DataFrame({'e':Elg,'r':rg}).groupby('e').r.mean()
print(peg.round(6).to_string())
print('mass train mean',mass.mean(),'target',mg.mean(),'ratio',mg.mean()/mass.mean())
```
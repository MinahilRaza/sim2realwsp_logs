HYPOTHESIS: in the target the finger actuators/grasp are weaker or differently balanced, so under the load of pulling the door the handle is pushed 1.3 cm off the gripper centre (finger 1 at its open limit). The hold becomes marginal: the door opens late, slips back, and the episode can end below 0.3 rad.

The aligned comparison shows that during the pull (offsets +80, +150) the target differs systematically. handle_to_eef y is −1.2 to −1.4 cm (z = −12), finger 1 is +1.4 cm more open (z = +12), the handle is turned back slightly, and the hinge is lower. Before contact the fingers already respond about 8% slower to the same commands. To tell weak grip from changed command semantics, I'll identify the free-running finger response during steps 0–40, before any contact, in both environments. The models compared are sign(a7) against linear a7.

```python
def finger_data(O,A,T=40):
    w = O[:,:,60]-O[:,:,61]          # width
    c = (O[:,:,60]+O[:,:,61])/2
    a = A[:,:,7]
    X=[];Y=[]
    for i in range(O.shape[0]):
        for t in range(2,T):
            dw = w[i,t+1]-w[i,t]
            X.append([np.sign(a[i,t]), a[i,t], w[i,t], w[i,t]-w[i,t-1], np.sign(a[i,t-1]), a[i,t-1], 1.0]); Y.append(dw)
    return np.array(X),np.array(Y)
def ols(X,Y,cols):
    Xs=X[:,cols]; beta,*_=np.linalg.lstsq(Xs,Y,rcond=None)
    r2=1-((Y-Xs@beta)**2).sum()/((Y-Y.mean())**2).sum()
    return beta,r2
Xtr,Ytr=finger_data(O_tr,A_tr); Xtg,Ytg=finger_data(O_tg,A_tg)
for name,cols in [('sign only',[0,2,3,6]),('lin a only',[1,2,3,6]),('sign+lin',[0,1,2,3,6]),('sign cur+prev',[0,4,2,3,6]),('lin cur+prev',[1,5,2,3,6])]:
    btr,r2tr=ols(Xtr,Ytr,cols); btg,r2tg=ols(Xtg,Ytg,cols)
    print(name,"train r2 %.3f"%r2tr, np.round(btr,4),"| target r2 %.3f"%r2tg, np.round(btg,4))
# Also check pooled: first 20 train only
Xt20,Yt20=finger_data(O_tr[:20],A_tr[:20])
for name,cols in [('sign only',[0,2,3,6]),('lin a only',[1,2,3,6])]:
    b,r=ols(Xt20,Yt20,cols); print("train20",name,"%.3f"%r,np.round(b,4))
# gripper width trajectory when a7>0 consistently first steps
print("mean width t=0..12 tr", np.round((O_tr[:,:13,60]-O_tr[:,:13,61]).mean(0),4))
print("mean width t=0..12 tg", np.round((O_tg[:,:13,60]-O_tg[:,:13,61]).mean(0),4))
print("mean width t=0..12 tr20", np.round((O_tr[:20,:13,60]-O_tr[:20,:13,61]).mean(0),4))
```
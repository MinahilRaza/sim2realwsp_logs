HYPOTHESIS: The target environment delays the actions by 2 control steps (100 ms), and the arm also seems to respond about 22% less per unit action.

With identical state and action, nothing moves in the target for two steps. At t=2 the gripper then moves exactly as it did in training at t=0 (0.0208 to 0.0215), and the arm moves with the same pattern at ~0.78 of the velocity. This looks like a pure 2-step action latency plus a weaker arm response (the gripper is not weakened). I test it with one-step models of the data (not of the policy): for each joint, regress qd[t+1] on qd[t] and action[t-d] for d=0..5 in free space, for both environments. If target R² peaks clearly at d=2 and training peaks at d=0, the latency is confirmed. The coefficient on the action then tells me the gain difference.

```python
def reg(Ob,Ac,E,T0,T1,d):
    out=[]
    for j in range(7):
        X=[];Y=[]
        for e in E:
            for t in range(max(T0,d),T1):
                X.append([Ob[e,t,31+j],Ac[e,t-d,j],1]);Y.append(Ob[e,t+1,31+j])
        X=np.array(X);Y=np.array(Y);c,res,_,_=np.linalg.lstsq(X,Y,rcond=None)
        out.append((1-((Y-X@c)**2).sum()/((Y-Y.mean())**2).sum(),c[0],c[1]))
    return np.array(out)
for nm,Ob,Ac in [('train',O,A),('target',P,B)]:
    for d in range(6):
        r=reg(Ob,Ac,range(20),0,60,d); print(nm,d,'R2',r[:,0],'mean',r[:,0].mean())
        if d in(0,2): print('   decay',r[:,1],'\n   gain',r[:,2])
# gripper delay: finger velocity vs gripper command; when the command first switches to close vs when fingers respond
for e in [0,1,2,5]:
    ca=B[e,:,7]; t1=np.argmax(ca>0); print('target seed',ta['seed'][e],'first close cmd',t1,'cmds',ca[t1-2:t1+8],'fw',(P[e,t1-2:t1+8,56]-P[e,t1-2:t1+8,57]))
    ca=A[e,:,7]; t1=np.argmax(ca>0); print('  train first close cmd',t1,'cmds',ca[t1-2:t1+8],'fw',(O[e,t1-2:t1+8,56]-O[e,t1-2:t1+8,57]))
```
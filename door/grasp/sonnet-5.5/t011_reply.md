HYPOTHESIS: the target dynamics are not the only suspect; the observations may also be inconsistent with training (for example a delayed or filtered velocity or acceleration channel). That would shift the policy's computation, in particular its a7 (open/close) output.

Mid-episode, in the target, the handle slips relative to the gripper right after the turn completes (q1 jumps to its 0.04 limit, handle y offset jumps by −1.3 to −2 cm) while the policy's a7 is negative or hovering. In training the same phase has mostly positive a7. So either the policy's a7 differs systematically (an input shift) or the grip physics differ. Before attributing it to dynamics, I'll check the internal consistency of the observation channels in both datasets: handle_to_eef = handle − eef, joint_vel against differenced joint_pos, joint_acc against differenced joint_vel, gripper_qvel against differenced gripper_qpos, and sin/cos.

```python
def consist(O,name):
    r={}
    r['h2e']=np.abs(O[...,10:13]-(O[...,3:6]-O[...,49:52])).max()
    r['d2e']=np.abs(O[...,7:10]-(O[...,0:3]-O[...,49:52])).max()
    r['cos']=np.abs(O[...,21:28]-np.cos(O[...,14:21])).max()
    r['sin']=np.abs(O[...,28:35]-np.sin(O[...,14:21])).max()
    dq=(O[:,1:,14:21]-O[:,:-1,14:21])/0.05
    # compare vel(t) to dq forward (t->t+1) and backward (t-1->t)
    v=O[:,:,35:42]
    def corr(a,b): return np.corrcoef(a.ravel(),b.ravel())[0,1]
    r['vel~fwd diff']=corr(v[:,:-1],dq); r['vel~bwd diff']=corr(v[:,1:],dq)
    r['vel/fwd slope']=(v[:,:-1]*dq).sum()/(dq*dq).sum(); r['vel/bwd slope']=(v[:,1:]*dq).sum()/(dq*dq).sum()
    dv=(O[:,1:,35:42]-O[:,:-1,35:42])/0.05; ac=O[:,:,42:49]
    r['acc~fwd dv']=corr(ac[:,:-1],dv); r['acc~bwd dv']=corr(ac[:,1:],dv)
    r['acc/bwd slope']=(ac[:,1:]*dv).sum()/(dv*dv).sum()
    dg=(O[:,1:,60:62]-O[:,:-1,60:62])/0.05; gvv=O[:,:,62:64]
    r['gvel~fwd']=corr(gvv[:,:-1],dg); r['gvel~bwd']=corr(gvv[:,1:],dg)
    r['gvel/bwd slope']=(gvv[:,1:]*dg).sum()/(dg*dg).sum()
    print(name,{k:round(float(v_),4) for k,v_ in r.items()})
consist(O_tr,'train'); consist(O_tg,'target'); consist(O_tr[:20],'train20')
# also eef_pos vs. FK-ish: handle_pos static before contact?  quat norms
print("quat norm tr/tg", np.linalg.norm(O_tr[...,52:56],axis=-1).mean(), np.linalg.norm(O_tg[...,52:56],axis=-1).mean())
# observation distribution overall: mean and std per field, tr vs tg (matched 20)
d=[]
for k,s in OBS_FIELDS.items():
    a=O_tr[:20,:,s]; b=O_tg[:,:,s]
    d.append((k, np.abs(a.mean((0,1))-b.mean((0,1))).max(), a.std((0,1)).max(), b.std((0,1)).max()))
print(pd.DataFrame(d,columns=['field','max|dmean|','std_tr','std_tg']).round(4).to_string())
```
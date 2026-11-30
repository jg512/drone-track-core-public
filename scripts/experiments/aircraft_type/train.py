import numpy as np, torch, torch.nn as nn, sys, json
torch.set_num_threads(2)
CL=['drone','airplane','helicopter']
def net():
    def blk(a,b): return nn.Sequential(nn.Conv2d(a,b,3,padding=1,bias=False),nn.BatchNorm2d(b),nn.ReLU(),nn.MaxPool2d(2))
    return nn.Sequential(blk(1,12),blk(12,24),blk(24,48),nn.Conv2d(48,48,3,padding=1),nn.ReLU(),nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Dropout(0.3),nn.Linear(48,3))
def norm(x):                      # per-crop brightness/contrast normalisation (sky, thermal, exposure all differ)
    x=x.float(); m=x.mean((2,3),keepdim=True); s=x.std((2,3),keepdim=True)+4.0; return (x-m)/s
def augment(xb,g):
    B=xb.shape[0]
    if True:
        flip=torch.rand(B,generator=g)<0.5; xb=torch.where(flip[:,None,None,None],xb.flip(3),xb)
    th=(torch.rand(B,generator=g)-0.5)*0.5; sc=0.8+0.45*torch.rand(B,generator=g); tx=(torch.rand(B,2,generator=g)-0.5)*0.2
    A=torch.zeros(B,2,3); A[:,0,0]=torch.cos(th)/sc; A[:,0,1]=-torch.sin(th)/sc; A[:,1,0]=torch.sin(th)/sc; A[:,1,1]=torch.cos(th)/sc; A[:,:,2]=tx
    grid=nn.functional.affine_grid(A,xb.shape,align_corners=False); xb=nn.functional.grid_sample(xb,grid,padding_mode='border',align_corners=False)
    low=torch.rand(B,generator=g)<0.4                      # simulate a smaller / blurrier target
    if low.any():
        k=nn.functional.interpolate(nn.functional.interpolate(xb[low],size=(12,12),mode='area'),size=(32,32),mode='bilinear',align_corners=False); xb[low]=k
    xb=xb*(0.7+0.6*torch.rand(B,1,1,1,generator=g))+torch.randn(xb.shape,generator=g)*0.08
    inv=torch.rand(B,generator=g)<0.15; xb=torch.where(inv[:,None,None,None],-xb,xb)   # dark-on-bright vs bright-on-dark
    return xb
def fit(X,y,epochs=60,seed=0):
    g=torch.Generator().manual_seed(seed); torch.manual_seed(seed)
    m=net(); opt=torch.optim.AdamW(m.parameters(),2e-3,weight_decay=1e-3)
    Xt=norm(torch.from_numpy(X)[:,None]); yt=torch.from_numpy(y).long()
    w=1.0/np.bincount(y,minlength=3).clip(1); pw=torch.from_numpy(w[y]/w[y].sum()).double()
    sched=torch.optim.lr_scheduler.OneCycleLR(opt,3e-3,total_steps=epochs*8)
    for ep in range(epochs):
        m.train()
        for _ in range(8):
            idx=torch.multinomial(pw,64,replacement=True,generator=g)
            xb=augment(Xt[idx].clone(),g); loss=nn.functional.cross_entropy(m(xb),yt[idx],label_smoothing=0.1)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    m.eval(); return m
def predict(m,X):
    with torch.no_grad(): return torch.softmax(m(norm(torch.from_numpy(X)[:,None])),1).numpy()
UNK=0.6
def vote(P):
    lab=np.where(P.max(1)>=UNK,P.argmax(1),-1); known=lab[lab>=0]
    return ('unknown' if len(known)<0.3*len(lab) else CL[np.bincount(known,minlength=3).argmax()]), lab
if __name__=='__main__':
    tr=np.load('./train.npz'); X,y,v=tr['X'],tr['y'],tr['v']
    if sys.argv[1]=='loco':
        rows=[]; fr_ok=0; fr_n=0
        for c in np.unique(v):
            m=fit(X[v!=c],y[v!=c]); P=predict(m,X[v==c]); truth=CL[np.bincount(y[v==c]).argmax()]
            vv,lab=vote(P); fr_ok+=int((lab==y[v==c]).sum()); fr_n+=int((v==c).sum())
            rows.append((int(c),truth,vv,round(float((lab==y[v==c]).mean()),2),round(float((lab==-1).mean()),2))); print(rows[-1],flush=True)
        print('LOCO frame accuracy', round(fr_ok/fr_n,3), 'clip votes correct', sum(r[1]==r[2] for r in rows),'/',len(rows))
    else:
        m=fit(X,y); torch.save(m.state_dict(),'./final.pt')
        va=np.load('./valid.npz'); Xv,yv,vv_=va['X'],va['y'],va['v']; P=predict(m,Xv)
        for c in np.unique(vv_):
            vt,lab=vote(P[vv_==c]); print('valid clip',int(c),'truth',CL[np.bincount(yv[vv_==c]).argmax()],'vote',vt,'frame acc',round(float((lab==yv[vv_==c]).mean()),2),'unknown',round(float((lab==-1).mean()),2))
        lab=np.where(P.max(1)>=UNK,P.argmax(1),-1)
        print('valid frame accuracy', round(float((lab==yv).mean()),3), 'per class recall', [round(float((lab[yv==k]==k).mean()),2) for k in range(3)])
        m.eval(); torch.onnx.export(m,torch.zeros(1,1,32,32),'./aircraft_type.onnx',input_names=['x'],output_names=['logits'],opset_version=17,dynamo=False)

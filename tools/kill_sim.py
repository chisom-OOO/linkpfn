"""Worlds of linked prices: some links real, most not. Returns, prices and the true predictable part."""
import torch, math
def worlds(B,N,T,g,shift=False,null=False,bounce=None):
    r=lambda *s:torch.rand(*s,generator=g); n=lambda *s:torch.randn(*s,generator=g)
    vol=torch.exp(.4*n(B,N)); load=(1+.4*n(B,N))*(r(B,1)<.75); fv=.3+.9*r(B,1)
    k=r(B,1,1,1)*(2.0 if not shift else 3.5)/N                             # how many links this world tends to have
    on=(r(B,N,N,3)<k/3*1.0)
    eff=torch.exp(math.log(.04)+(math.log(.35)-math.log(.04))*r(B,N,N,3))*torch.sign(r(B,N,N,3)-.5)
    A=on*eff                                                                # A[b,j,i,l]: i leads j by l+1
    eye=torch.eye(N).bool()[None,:,:]
    con=(r(B,N,N)<r(B,1,1)*1.0/N)&~eye; kap=torch.exp(math.log(.004)+(math.log(.12)-math.log(.004))*r(B,N,N))*con
    if null: A=A*0; kap=kap*0
    df=torch.where(r(B,1)<.5,torch.full((B,1),30.),3.+4*r(B,1)) if not shift else torch.full((B,1),3.5)
    base=n(T,B,N); chi=torch.distributions.Chi2(df.expand(B,N)).sample((T,)) ; e=base*torch.sqrt((df-2)/chi)
    f=n(T,B,1)
    if shift: reg=torch.exp(.6*torch.sin(torch.arange(T)[:,None,None]/(40+100*r(1,B,1)))); e=e*reg; f=f*reg
    R=torch.zeros(T,B,N);M=torch.zeros(T,B,N);P=torch.zeros(B,N);h=[torch.zeros(B,N)]*3
    for t in range(T):
        mu=torch.einsum('bji,bi->bj',A[...,0],h[0])+torch.einsum('bji,bi->bj',A[...,1],h[1])+torch.einsum('bji,bi->bj',A[...,2],h[2])
        mu=mu-(kap*(P[:,:,None]-P[:,None,:])).sum(2)
        x=mu+load*fv*f[t]+e[t]; x=x.clamp(-15,15); M[t]=mu;R[t]=x;P=P+x;h=[x,h[0],h[1]]
    # what you see is the traded price: it hops between bid and ask and sits on a tick grid
    s=(r(B,N)*.6*(r(B,1)<.6)) if bounce is None else torch.full((B,N),bounce); S=torch.sign(r(T,B,N)-.5)*s; O=R+S-torch.cat([torch.zeros(1,B,N),S[:-1]])
    links=torch.cat([on[...,l] if not null else on[...,l]&False for l in range(3)],2); off=~torch.eye(N).bool(); idx=torch.stack([torch.where(off[j])[0] for j in range(N)])
    gl=torch.gather(con&(not null),2,idx[None].expand(B,N,N-1))
    return O.permute(1,2,0)*vol[:,:,None],M.permute(1,2,0)*vol[:,:,None],torch.cat([links,gl],2).float(),R.permute(1,2,0)*vol[:,:,None]
def features(R,C):
    """R: B,N,T returns; first C columns are the history we may fit on. Row t of X predicts return t."""
    B,N,T=R.shape; sd=R[...,:C].std(-1,keepdim=True)+1e-9; Z=R/sd; P=Z.cumsum(-1)
    L=[torch.nn.functional.pad(Z,(l,0))[...,:T] for l in (1,2,3)]           # B,N,T
    lag=torch.stack(L,1).reshape(B,3*N,T)                                    # shared by all targets
    P1=torch.nn.functional.pad(P,(1,0))[...,:T]; Pc=P1[...,3:C]; m=Pc.mean(-1,keepdim=True); Q=P1-m; Qc=Q[...,3:C]
    cov=torch.einsum('bit,bjt->bij',Qc,Qc); beta=cov/cov.diagonal(dim1=1,dim2=2)[:,:,None]   # i explains j
    gap=Q[:,None,:,:]-beta.permute(0,2,1)[...,None]*Q[:,:,None,:]           # target j is dim1? fixed below
    # gap[b,j,i,t] = P_j - beta_ij P_i
    gap=Q[:,:,None,:]-beta.permute(0,2,1)[...,None]*Q[:,None,:,:]
    off=~torch.eye(N).bool(); idx=torch.stack([torch.where(off[j])[0] for j in range(N)])
    gap=torch.gather(gap,2,idx[None,:,:,None].expand(B,N,N-1,T)); gs=gap[...,3:C].std(-1,keepdim=True)+1e-9; gap=gap/gs
    X=torch.cat([lag[:,None].expand(B,N,3*N,T),gap],2)                       # B,N,F,T
    own=torch.zeros(N,4*N-1); typ=torch.zeros(4*N-1,4)
    for l in range(3): typ[l*N:(l+1)*N,l]=1; own[torch.arange(N),l*N+torch.arange(N)]=1
    typ[3*N:,3]=1
    return X,Z,sd,typ,own

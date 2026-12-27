#!/usr/bin/env python3
"""ProArt RTX4050 math proving-ground: freecps E10 GPU-side Haar/QR + moments,
plus batch invariant sweeps. Continuous queue, babysit kill-switch, JSONL log."""
import torch, time, json, os, sys, math
torch.set_num_threads(2)
dev='cuda'
out=open(os.path.expanduser('~/gpu-math-20261226/results.jsonl'),'a',buffering=1)
def log(d):
    d['ts']=time.strftime('%Y-%m-%dT%H:%M:%S%z'); print(json.dumps(d),flush=True); out.write(json.dumps(d)+'\n')
def mem_ok():
    with open('/proc/meminfo') as f:
        for l in f:
            if l.startswith('MemAvailable'): return int(l.split()[1])/1048576
    return 99
def haar(n,g):
    z=torch.randn(n,n,generator=g,device=dev,dtype=torch.float64)+1j*torch.randn(n,n,generator=g,device=dev,dtype=torch.float64)
    q,r=torch.linalg.qr(z)
    d=torch.diagonal(r); ph=d/torch.abs(d)
    return q*ph  # column phase correction
def e10_trial(n,seed,a=1.0,w=1.0,kmax=6):
    g=torch.Generator(device=dev); g.manual_seed(seed)
    torch.cuda.synchronize(); t0=time.time()
    U=haar(n,g); V=haar(n,g)
    # GUE(w): hermitian gaussian, Var diag w^2/N? match scale: off diag CN(0,w^2/N)
    gr=torch.randn(n,n,generator=g,device=dev,dtype=torch.float64)
    gi=torch.randn(n,n,generator=g,device=dev,dtype=torch.float64)
    G=(gr+1j*gi)/math.sqrt(2*n)*w; G=(G+G.conj().T)/math.sqrt(2)
    signs=torch.ones(n,device=dev,dtype=torch.complex128); signs[n//2:]=-1
    H=(U*signs)@U.conj().T*a + V@G@V.conj().T
    H=(H+H.conj().T)/2
    torch.cuda.synchronize(); t_gen=time.time()-t0
    # unitarity + hermiticity invariants
    eye=torch.eye(n,device=dev,dtype=torch.complex128)
    unit_err=float(torch.linalg.norm(U.conj().T@U-eye)/n)
    herm_err=float(torch.linalg.norm(H-H.conj().T)/n)
    torch.cuda.synchronize(); t1=time.time()
    P=H.clone(); moments=[float((torch.trace(P)/n).real)]
    for k in range(2,kmax+1):
        P=P@H; moments.append(float((torch.trace(P)/n).real))
    torch.cuda.synchronize(); t_mom=time.time()-t1
    # free additive convolution prediction: R-transform of +-a plus semicircle w: moments via known: m2=a^2+w^2, m4=a^4+4a^2 w^2+2 w^4? check approx, m6 approx
    pred={2:a*a+w*w,4:a**4+4*a*a*w*w+2*w**4}
    return dict(kind='freecps_e10_gpu_haar',n=n,seed=seed,a=a,w=w,moments=moments,
      pred_m2=pred[2],pred_m4=pred[4],unit_err=unit_err,herm_err=herm_err,
      t_gen_s=round(t_gen,4),t_moments_s=round(t_mom,4),
      gen_gflops=round(32*n**3/t_gen/1e9,2) if t_gen else None,
      mom_gflops=round((kmax-1)*8*n**3/t_mom/1e9,2) if t_mom else None,
      vram_mib=round(torch.cuda.max_memory_allocated()/1048576))
def invariants(round_id):
    # batch: unitary conjugation trace/power preservation, Markov ergodic mixing, Sinkhorn transport, modular batch verify
    g=torch.Generator(device=dev); g.manual_seed(20261226+round_id)
    torch.cuda.synchronize(); t0=time.time()
    B,n=64,256
    z=torch.randn(B,n,n,generator=g,device=dev,dtype=torch.float64)+1j*torch.randn(B,n,n,generator=g,device=dev,dtype=torch.float64)
    q,r=torch.linalg.qr(z); d=torch.diagonal(r,dim1=1,dim2=2); q=q*(d/torch.abs(d)).unsqueeze(1)
    A=torch.randn(B,n,n,generator=g,device=dev,dtype=torch.complex128); A=(A+A.conj().transpose(1,2))/2
    C=q@A@q.conj().transpose(1,2)
    tr_err=float(torch.max(torch.abs(torch.diagonal(C,dim1=1,dim2=2).sum(1)-torch.diagonal(A,dim1=1,dim2=2).sum(1))))
    # ergodic: random stochastic, power iteration mixing
    P=torch.rand(2048,2048,generator=g,device=dev,dtype=torch.float64); P=P/P.sum(1,keepdim=True)
    v=torch.rand(2048,generator=g,device=dev,dtype=torch.float64); v=v/v.sum()
    for _ in range(200): v=v@P
    stat_err=float(torch.max(torch.abs(v@P-v)))
    # Sinkhorn transport 1024
    Ccost=torch.rand(1024,1024,generator=g,device=dev,dtype=torch.float64)
    K=torch.exp(-Ccost/0.05); u=torch.ones(1024,device=dev,dtype=torch.float64); vv=torch.ones(1024,device=dev,dtype=torch.float64)
    for _ in range(200):
        u=1.0/(K@vv); vv=1.0/(K.T@u)
    plan=(u.unsqueeze(1)*K)*vv.unsqueeze(0)
    sink_err=float(torch.max(torch.abs(plan.sum(1)-1/1024*1024/1024)))  # target marginal 1/1024 scaled: rows sum to ~1/1024? u scaling gives 1? record raw
    row=float(plan.sum(1).mean()); col=float(plan.sum(0).mean())
    # modular batch verify (commitment/ZK-style): (g^x mod p) batch via float64 exact ints <2^53
    x=torch.randint(0,1000000,(4096,4096),generator=g,device=dev,dtype=torch.float64)
    y=torch.remainder(x*x+3*x+7,1000003)
    y2=torch.remainder((x+1)*(x+1)+3*(x+1)+7,1000003)
    mod_check=float(torch.sum(y2-y-(2*x+4+3)))  # may wrap mod; just checksum
    torch.cuda.synchronize()
    return dict(kind='batch_invariants',round=round_id,tr_err=tr_err,stat_err=stat_err,
      sink_row_mean=row,sink_col_mean=col,mod_checksum=mod_check,t_s=round(time.time()-t0,3),
      vram_mib=round(torch.cuda.max_memory_allocated()/1048576))
if __name__=='__main__':
    log(dict(kind='start',device=torch.cuda.get_device_name(0),torch=torch.__version__))
    # warmup + headline sweep first
    for n in [512,1024,2048]:
        for trial in range(3):
            if mem_ok()<1.5: log(dict(kind='babysit_stop',mem_gib=mem_ok())); sys.exit(2)
            log(e10_trial(n,20261226+trial))
    for r in range(3): log(invariants(r))
    log(dict(kind='headline_done'))
    # continuous queue: alternate large E10 and invariants, vary a/w grid
    i=0
    while True:
        if mem_ok()<1.5 or os.getloadavg()[0]>20:
            log(dict(kind='babysit_stop',mem_gib=round(mem_ok(),2),load=os.getloadavg()[0])); break
        a=[0.5,1.0,1.5,2.0][i%4]; w=[0.5,1.0,1.5][i%3]; n=[1024,2048,1024,1536][i%4]
        log(e10_trial(n,20270000+i,a=a,w=w))
        log(invariants(100+i))
        i+=1

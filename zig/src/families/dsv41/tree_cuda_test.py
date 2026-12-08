"""Run r37 CUDA byte-layout and numerical checks on one local sm_75 GPU."""
import argparse
import ctypes as ct
import math
import sys
from pathlib import Path

import torch

I = ct.c_int
P = ct.c_void_p
D = "cuda"


def check(err):
    if err:
        raise RuntimeError(f"CUDA driver error {err}")


class Driver:
    def __init__(self, path):
        torch.cuda.init()
        torch.empty(1, device=D)
        self.lib = ct.CDLL("libcuda.so.1")
        self.module = P()
        check(self.lib.cuModuleLoad(ct.byref(self.module), str(path.resolve()).encode()))

    def run(self, name, grid, block, *args):
        f = P()
        check(self.lib.cuModuleGetFunction(ct.byref(f), self.module, f"tf_tree_{name}".encode()))
        values = [P(a.data_ptr()) if isinstance(a, torch.Tensor) else I(a) if isinstance(a, int) else a for a in args]
        pointers = (P * len(values))(*(ct.addressof(a) for a in values))
        check(self.lib.cuLaunchKernel(f, *grid, *block, 0, P(torch.cuda.current_stream().cuda_stream), pointers, None))


class Commit(ct.Structure):
    _fields_ = [(name, I) for name in ("q0", "slot", "base", "end", "ring_rows", "raw_rows", "n")] + [("path", I * 6)]


def stats(driver, peak):
    cols = 64640
    base = torch.randn(2, cols, device=D)
    bias = torch.randn(2, cols, device=D, dtype=torch.float16)
    records = []
    for rank in range(2):
        slot = torch.tensor([rank - 1], dtype=torch.int, device=D)
        unused = torch.full_like(bias[rank], 17)
        part = torch.empty(((cols+255)//256, 12), dtype=torch.int, device=D)
        out = torch.empty(12, dtype=torch.int, device=D)
        base[rank, 37] = peak
        bias[rank, 37] = 0
        # Both top tokens tie across shards at a large shift. Cached and uncached paths differ.
        base[rank] += 300
        driver.run("markov_tiles", (part.shape[0],1,1),(256,1,1),base[rank],
                   bias[rank] if rank==0 else unused, unused if rank==0 else bias[rank],
                   slot,0,cols,rank*cols,part)
        driver.run("markov_rank",(1,1,1),(256,1,1),part,part.shape[0],out)
        record = out.cpu()
        logits = (base[rank]+bias[rank].float()).cpu().double()
        local = torch.argsort(logits, descending=True,stable=True)[:4]
        assert torch.equal(record[4:8].long(), local+rank*cols)
        assert torch.equal(record[:4].view(torch.float).double(), logits[local])
        records.append((record, logits))
    logits = torch.cat([x for _,x in records])
    maximum = max(r.view(torch.float)[8].item() for r,_ in records)
    mass = sum(r.view(torch.float)[9].item()*math.exp(r.view(torch.float)[8].item()-maximum) for r,_ in records)
    error = abs(maximum + math.log(mass) - torch.logsumexp(logits,0).item())
    assert error<1e-5
    return error


def byte_data(rows, width):
    return torch.randint(0, 256, (rows,width), dtype=torch.uint8, device=D)


def topology(driver, kernels, parents, q0, ratio, pass_no):
    hd, window, ring, raw, slot, base = 512,128,144,64,1,32
    n=len(parents)
    paths=[]
    for r,p in enumerate(parents):
        paths.append(([r] if p<0 else paths[p]+[r]))
    pos=[q0+len(path)-1 for path in paths]
    rows=torch.tensor([[pos[i],sum(1<<j for j in path),slot*ring,parents[i],base] for i,path in enumerate(paths)],device=D,dtype=torch.int)
    history=(torch.randn((2*ring,hd),device=D)*0.07+pass_no*0.025).bfloat16()
    tree=(torch.randn((ring,hd),device=D)*0.07).bfloat16()
    view=torch.zeros((n,window,hd),dtype=torch.bfloat16,device=D)
    driver.run("window",(window,n,1),(64,1,1),history,tree,view,rows,window,ring,hd//8)
    width = 64
    last=max(pos)
    live=byte_data((base+last+70)//ratio,hd//2)
    scale=torch.full((len(live),hd//16),0x18,dtype=torch.uint8,device=D)  # E4M3 0.0625
    staged=byte_data(n,hd//2)
    staged_scale=torch.full((n,hd//16),0x20,dtype=torch.uint8,device=D)
    picks=torch.full((n,width),-1,dtype=torch.long,device=D)
    for r,p in enumerate(pos):
        # The production indexer selects distinct logical groups and pads with -1.
        groups=(p+1)//ratio
        recent=list(range(max(0,groups-6),groups))
        older=torch.randperm(max(0,groups-6)).tolist()[:width-len(recent)]
        chosen=older+recent
        picks[r,:len(chosen)]=torch.tensor(chosen,dtype=torch.long,device=D)
    assembled=byte_data(n*width,hd//2)
    assembled_s=byte_data(n*width,hd//16)
    idx=torch.empty_like(picks)
    driver.run("packed",((width+7)//8,n,1),(32,8,1),live,scale,staged,staged_scale,assembled,assembled_s,picks,idx,rows,width,ratio,hd//8,hd//64,1,0)

    # Decode packed E2M1 bytes in the same split-half channel layout as _comp_keys.
    lut=torch.tensor([0,.5,1,1.5,2,3,4,6,0,-.5,-1,-1.5,-2,-3,-4,-6],device=D)
    def decode(c,s):
        values=torch.cat((lut[(c&15).long()],lut[(c>>4).long()]),dim=-1)
        return (values*s.view(torch.float8_e4m3fn).float().repeat_interleave(16,-1)).bfloat16()

    heads=16
    qrows=torch.randn((n,heads,hd),device=D).bfloat16()
    sinks=torch.full((heads,),.23,device=D)
    positions=torch.tensor(pos,device=D)
    zeros=torch.zeros(n,device=D,dtype=torch.long)
    # sm_75 lacks E4M3 conversion. Decode exactly representable packed rows before the stock kernel.
    decoded=decode(assembled,assembled_s)
    kwargs=dict(scale=hd**-.5,window=window,ring=True,wlo=zeros,pos=positions,sink=sinks)
    args=dict(q=qrows, wsrc=view.flatten(0,1), comp=decoded,idx=idx,
              wbase=torch.arange(n,device=D)*window,cbase=zeros,ring_rows=window,**kwargs)
    output=kernels.sparse_attn(**args)
    angles=torch.arange((last+1)*32,device=D).reshape(-1,32).float()*.013
    suh=torch.randn((heads,hd),device=D).half()
    xh=torch.empty_like(qrows,dtype=torch.half)
    rotate=(angles.cos(),angles.sin(),64,suh,xh,heads)
    rotated=kernels.sparse_attn(**args,rot=rotate)
    error=0.
    quantization_floor=0.
    for r,path in enumerate(paths):
        logical=list(range(max(0,pos[r]-window+1),pos[r]+1))
        expected=torch.stack([history[slot*ring+p%ring] if p<q0 else tree[(q0+path[p-q0])%ring] for p in logical])
        got=view[r,[p%window for p in logical]]
        assert torch.equal(got,expected)
        visible=[]
        for j,i in enumerate(picks[r].tolist()):
            p=(i+1)*ratio-1
            if i<0 or p>pos[r]:
                assert int(idx[r,j])==-1
                continue
            a=r*width+j
            assert int(idx[r,j])==a
            old=p<q0
            src=base//ratio+i if old else path[p-q0]
            key=(live if old else staged)[src]
            sc=(scale if old else staged_scale)[src]
            assert torch.equal(assembled[a],key) and torch.equal(assembled_s[a],sc)
            visible.append(decode(key,sc))
        exact=torch.cat([expected,torch.stack(visible)]).double() if visible else expected.double()
        serial_ring=history[slot*ring:(slot+1)*ring].clone()
        for d,node in enumerate(path): serial_ring[(q0+d)%ring]=tree[(q0+node)%ring]
        serial_comp=decode(live,scale)
        for d,node in enumerate(path):
            if (q0+d+1)%ratio==0: serial_comp[(base+q0+d)//ratio]=decode(staged[node],staged_scale[node])
        serial=dict(q=qrows[r:r+1],wsrc=serial_ring,comp=serial_comp,idx=picks[r:r+1],
                    wbase=zeros[:1],cbase=zeros[:1]+base//ratio,ring_rows=ring,
                    **dict(kwargs,pos=positions[r:r+1]))
        assert torch.equal(output[r],kernels.sparse_attn(**serial)[0])
        linear_xh=torch.empty_like(xh[:1])
        linear_rot=(*rotate[:4],linear_xh,heads)
        assert torch.equal(rotated[r],kernels.sparse_attn(**serial,rot=linear_rot)[0])
        assert torch.equal(xh[r],linear_xh[0])
        scores=qrows[r].double() @ exact.T/math.sqrt(hd)
        weights=torch.softmax(torch.cat([scores,sinks[:,None].double()],1),1)[:,:-1]
        target=weights@exact
        error=max(error,float((output[r].double()-target).abs().max()))
        quantization_floor=max(quantization_floor,float((target.bfloat16().double()-target).abs().max()))

    # Verify both raw projections' ancestor pairs, including the odd-root boundary.
    width=128
    old_k=byte_data(2*raw,4*width);old_s=byte_data(2*raw,4*width)
    new_k=byte_data(n,4*width);new_s=byte_data(n,4*width)
    out_k=byte_data(2*n,4*width);out_s=byte_data(2*n,4*width)
    driver.run("pairs",(n,1,1),(256,1,1),old_k,old_s,new_k,new_s,out_k,out_s,rows,width,raw,ring)
    for r,p in enumerate(pos):
        for j in range(2):
            want=p//2*2+j
            node=r if want==p else parents[r] if want<p else -1
            for old,new,out in ((old_k,new_k,out_k),(old_s,new_s,out_s)):
                assert torch.equal(out[2*r+j],new[node] if node>=0 else old[slot*raw+want%raw])

    # The complete live planes (including rejected slots and other streams) must equal a linear commit.
    path=max(paths,key=len)
    for count in range(1,len(path)+1):
        chosen=path[:count]
        descriptors=[]
        buffers=[]
        for kind in (0,0,1,1,2,2,3,3,4):
            words=7 if kind!=4 else 19
            src=byte_data(ring if kind==0 else n,4*words)
            dst=byte_data(2*ring+base+last+4,4*words)
            ref=dst.clone()
            for j,r in enumerate(chosen):
                p=q0+j
                target=[slot*ring+p%ring,slot*raw+p%raw,base+p,(base+p)//2 if p%2 else (base+last+32)//2-1,j][kind]
                ref[target]=src[(q0+r)%ring if kind==0 else r]
            descriptors += [src.data_ptr(),dst.data_ptr(),words | (kind<<32)]
            buffers.append((src,dst,ref))
        planes=torch.tensor(descriptors,dtype=torch.long,device=D)
        c=Commit(q0,slot,base,base+last+32,ring,raw,count,(I*6)(*chosen))
        driver.run("commit",(len(buffers),1,1),(256,1,1),planes,c)
        for _,dst,ref in buffers:
            assert torch.equal(dst,ref)
    return error,quantization_floor


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("cubin",type=Path)
    parser.add_argument("kernel_source",type=Path,help="local stock deepseek_v41/cuda/kernels.py")
    args=parser.parse_args()
    sys.path.insert(0,str(args.kernel_source.resolve().parent))
    import kernels
    kernels.set_switch("pdl", False)
    kernels.L2_DISCARD=False
    assert torch.cuda.get_device_capability()==(7,5)
    torch.manual_seed(37)
    driver=Driver(args.cubin)
    error=max(stats(driver, peak) for peak in (12,50))
    topologies=[[-1,0,1,2,3,4],[-1,0,0,1,2,3,4],[-1,0,1,0,3,2,1,5,7],[-1,0,0,1,0,3,2,6,5,1,8,2]]
    values=[topology(driver,kernels,p,q,ratio,bank) for p in topologies for q in (0,143) for ratio in (1,2) for bank in (0,1)]
    worst,floor=map(max,zip(*values))
    print(torch.cuda.get_device_name(),len(values),"attention cases, max_abs",worst,
          "FP64 to nearest BF16 floor",floor,"TP2 LSE error",error,flush=True)
    assert worst<=2.0*floor and worst<=2e-3, "absolute BF16 vs unrounded FP64 gate (within 2x BF16 quantization floor)"


if __name__=="__main__":
    main()


"""MetaX single-GPU incremental paged Prefill. No server or scheduler."""
import argparse, json, math, os, random, statistics, time
from pathlib import Path
from itertools import product
assert os.environ['MACA_VISIBLE_DEVICES']=='5'
import torch
import infinicore as ic
from infinilm.cache import PagedKVCacheConfig
from infinilm.distributed import DistConfig
from infinilm.infer_engine import InferEngine
from infinilm.modeling_utils import load_model_state_dict_by_file
from transformers import AutoTokenizer
ROOT=Path(__file__).resolve().parent
MODEL='/data-aisoft/mechdancer/models/Qwen3-8B'
BLOCK=256
KEYS=['MANGO','TIGER','WHITE','RIVER']
SEED=20261217
parser=argparse.ArgumentParser()
parser.add_argument('--warm',type=int,default=20)
parser.add_argument('--iters',type=int,default=100)
parser.add_argument('--smoke',action='store_true')
parser.add_argument('--tag',default='matrix')
args=parser.parse_args()
assert args.iters>0 and args.warm>=0

def prompt(i,n):
    def encode(k):
        content='Your key is '+KEYS[i]+'. Remember the key and ignore all padding words.\n'+' note'*k+'\nReply only with your key in uppercase. /no_think'
        rendered=tok.apply_chat_template([dict(role='user',content=content)],tokenize=False,add_generation_prompt=True,enable_thinking=False)
        return tok.encode(rendered,add_special_tokens=False)
    k=n-len(encode(0))
    k+=n-len(encode(k))
    tokens=encode(k)
    assert len(tokens)==n
    return tokens

def packed(seqs,past,stop,bank=0):
    # Each row has distinct physical pages. A full reference uses another bank.
    b=len(seqs)
    take=stop-past
    ids=[x for seq in seqs for x in seq[past:stop]]
    pages=(stop+BLOCK-1)//BLOCK
    tables=[list(range(bank+10*i,bank+10*i+pages)) for i in range(b)]
    slots=[row[j//BLOCK]*BLOCK+j%BLOCK for row in tables for j in range(past,stop)]
    assert 1<take and len(ids)==len(slots)==b*take and len(set(slots))==len(slots)
    assert all(r[-1]<128 and len(r)<=9 for r in tables)
    def i32(x):return ic.from_list(x,dtype=ic.int32)
    def i64(x):return ic.from_list(x,dtype=ic.int64)
    return dict(input_ids=i64([ids]),position_ids=i64(list(range(past,stop))*b),
        past_kv_lengths=i32([past]*b),total_kv_lengths=i32([stop]*b),
        input_offsets=i32([i*take for i in range(b+1)]),
        cu_seqlens=i32([i*stop for i in range(b+1)]),
        block_tables=i32(tables),slot_mapping=i64(slots),prefill_no_prefix=(past==0),
        temperature=1.,top_k=1,top_p=1.)

def fwd(x,skip=True):
    return engine.forward(**x,skip_sampling=skip)

def greedy(x):
    y=fwd(x,False)
    sync()
    return [int(n) for n in y.to_numpy().reshape(-1)]

def pct(a,p):
    i=p*(len(a)-1); f=i%1
    return a[math.floor(i)]*(1-f)+a[math.ceil(i)]*f

def measure(x,skip):
    for j in range(args.warm):
        y=fwd(x,skip)
        sync()
    a=[]
    for j in range(args.iters):
        sync()
        t0=time.perf_counter_ns()
        y=fwd(x,skip)
        sync()
        a.append((time.perf_counter_ns()-t0)/1e6)
    z=sorted(a)
    return dict(ms=a,median_ms=statistics.median(a),mean_ms=statistics.mean(a),
                p95_ms=pct(z,.95),min_ms=z[0],max_ms=z[-1])

def run(case,idx):
    hit,b,left=case
    total=hit+left
    seqs=[prompt(i,total) for i in range(b)]
    prefix=packed(seqs,0,hit)
    inc=packed(seqs,hit,total)
    full=packed(seqs,0,total,48)
    # The cached pages are generated only once. Nothing after this point
    # writes slots [0, hit) of any request in the measured bank.
    fwd(prefix);sync()
    before=greedy(inc)
    assert len(before)==b
    ref=greedy(full)
    assert len(ref)==b
    if idx==0:
        print("SMOKE",case,"cached",before,"reference",ref,"text",tok.batch_decode([[x] for x in before]),flush=True)
        assert before==ref,"first case token check"
    row=dict(case_index=idx,hit=hit,bs=b,left=left,total=total,new_tokens=b*left,
             cached_blocks_per_request=hit//BLOCK,reference=ref,first=before)
    for key,skip in ([("prefill",True),("sample",False)] if idx%2==0 else [("sample",False),("prefill",True)]):
        row[key]=measure(inc,skip)
    row['last']=greedy(inc)
    row['stable']=row['last']==before
    row['matches']=sum(a==b==c for a,b,c in zip(before,ref,row['last']))
    row['text']=tok.batch_decode([[x] for x in row['last']])
    return row

def sync():
    torch.cuda.synchronize(0)

if __name__=='__main__':
    assert torch.cuda.device_count()==1 and 'C550' in torch.cuda.get_device_name(0)
    print('START',time.strftime('%FT%T%z'),torch.cuda.get_device_name(0),torch.__version__,vars(args),flush=True)
    torch.manual_seed(SEED)
    tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    engine=InferEngine(MODEL,device=ic.device("cuda",0),distributed_config=DistConfig(1),
        cache_config=PagedKVCacheConfig(128,BLOCK,max_batch_size=4),
        enable_graph_compiling=False,attention_backend="flash-attn",
        weight_load_mode="sync",max_num_batched_tokens=18432)
    assert engine.forward_bypass_delay_ms is None
    load_model_state_dict_by_file(engine,MODEL,dtype=engine.dtype)
    sync()
    print('LOADED',engine.dtype,sorted(set(l.split()[-1] for l in Path('/proc/self/maps').read_text().splitlines()
        if any(k in l for k in ('libinfiniop.so','libinfinicore_cpp_api.so','_infinilm.')))),flush=True)
    first=(512,1,16)
    cases=list(product((512,1024,2048),(1,2,3,4),(16,32,48,64)))
    cases.remove(first)
    random.Random(SEED).shuffle(cases)
    cases=[first]+([] if args.smoke else cases)
    with (ROOT/(args.tag+'.jsonl')).open('x') as log:
        for idx,case in enumerate(cases):
            row=run(case,idx)
            print(json.dumps(row,ensure_ascii=True),file=log,flush=True)
            print('%s CASE %02d hit=%d bs=%d left=%d median=%.4f p95=%.4f greedy=%.4f matches=%d/%d stable=%s'%(
                time.strftime('%T'),idx+1,*case,row['prefill']['median_ms'],row['prefill']['p95_ms'],
                row['sample']['median_ms'],row['matches'],case[1],row['stable']),flush=True)
    print('DONE',len(cases),time.strftime('%FT%T%z'),flush=True)

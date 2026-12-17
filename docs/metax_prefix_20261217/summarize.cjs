const fs=require('node:fs'),assert=require('node:assert/strict');
process.chdir(__dirname);
const partial=process.argv.includes('--partial');
const data=fs.readFileSync(partial?'progress.jsonl':'samples.jsonl','utf8').trim().split(/\r?\n/).map(JSON.parse);
const cases=new Map(),metrics=[],details=[];
const modes=['prefill','sample'];
const median=t=>t.slice().sort((a,b)=>a-b).slice(49,51).reduce((a,b)=>a+b,0)/2;
const average=t=>t.reduce((a,b)=>a+b,0)/t.length;
const pct=(x,y)=>100*(x/y-1);
let count=0,correct=0,stable=0;
for (let [i,c] of data.entries()){
 const {hit:h,bs:b,left:l,total:t,new_tokens:n}=c;
 assert.equal(i,c.case_index);assert([512,1024,2048].includes(h));
 assert([1,2,3,4].includes(b)&&[16,32,48,64].includes(l));
 assert.equal(t,h+l);assert.equal(n,b*l);assert.equal(c.cached_blocks_per_request,h/256);
 const k=[h,b,l].join('/');
 assert(!cases.has(k));cases.set(k,c);
 assert(c.first.length===b&&c.reference.length===b&&c.last.length===b);
 assert.equal(c.matches,c.reference.filter((x,j)=>x===c.first[j]&&x===c.last[j]).length);
 count+=b;correct+=c.matches;stable+=c.first.filter((x,j)=>x===c.last[j]).length;
 const row={prefix:h,left:l,batch_size:b,tokens_per_seq:t,computed_tokens_in_batch:n,
            cached_blocks_per_seq:h/256,top1_matched:c.matches,all_stable:c.stable};
 for (const key of modes){
   const o=c[key],a=o.ms;
   assert.equal(a.length,100);assert(a.every(x=>Number.isFinite(x)&&x>0));
   const s=a.slice().sort((a,b)=>a-b);
   const vals={median_ms:median(a),mean_ms:average(a),p95_ms:s[94]*.95+s[95]*.05,min_ms:s[0],max_ms:s[99]};
   for (const [field,v] of Object.entries(vals)){
     assert(Math.abs(v-o[field])<1e-7);
     row[key+'_'+field]=+v.toFixed(6);
   }
   row[key+'_new_tok_s']=+(n*1000/vals.median_ms).toFixed(2);
   a.forEach((x,j)=>details.push({hit:h,left:l,bs:b,mode:key,iteration:j+1,batch_ms:x}));
 }
 metrics.push(row);
}
console.log('cases',data.length,'top1',correct,count,'stable',stable,'durations',details.length);
if(!partial){assert.equal(data.length,48);assert.equal(count,120);assert.equal(details.length,9600)}
metrics.sort((x,y)=>x.prefix-y.prefix||x.batch_size-y.batch_size||x.left-y.left);
const write=(f,rows)=>fs.writeFileSync(f+'.csv',[Object.keys(rows[0]).join(','),...rows.map(row=>Object.values(row).join(',')),''].join('\n'));
if(!partial){write('metrics',metrics);write('iterations',details)}
for(const key of modes){
 console.log(key);
 for(const h of [512,1024,2048])for(const b of [1,2,3,4]){
   console.log([h,b,...[16,32,48,64].map(l=>cases.get([h,b,l].join('/'))?.[key].median_ms.toFixed(2)??'-')].join(' '));
 }
}
for (const c of data) if(c.matches!==c.bs)console.log('MISMATCH',c.hit,c.bs,c.left,c.first,c.reference,c.last);
const ratio=data.map(c=>c.prefill.p95_ms/c.prefill.median_ms);
console.log('largest P95/P50',Math.max(...ratio),'max ms',Math.max(...data.map(c=>c.prefill.max_ms)));
if(!partial){
 for(const left of [16,32,48,64]){
   const q=(hit,b)=>cases.get([hit,b,left].join('/')).prefill.median_ms;
   console.log('prefix increase left',left,...[1,2,3,4].map(b=>pct(q(2048,b),q(512,b)).toFixed(1)));
 }
 if(fs.existsSync('report.tpl'))fs.writeFileSync('results.html',fs.readFileSync('report.tpl','utf8').replace('/*BENCH*/',JSON.stringify(data)));
}

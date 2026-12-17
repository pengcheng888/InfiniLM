<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>MetaX C550 · 增量 Prefill</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f3f6f7;color:#152f43;font:15px/1.6 system-ui,"Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}main{max-width:1000px;margin:auto;padding:26px}section{border:1px solid #d8e2e6;border-radius:14px;padding:22px;background:white;margin:16px 0}h1{font-size:27px;margin:4px 0}h2{font-size:18px;margin:4px 0 12px}small,.help{font-size:14px;color:#526877}p{margin:6px 0}.flex{display:flex;gap:14px 20px;flex-wrap:wrap;align-items:center}select{font:inherit;color:#183146;background:white;border:1px solid #b0c1ce;border-radius:7px;padding:5px}table{table-layout:fixed;border-collapse:separate;border-spacing:3px;width:100%;text-align:center;font-size:16px}th{font-weight:550;font-size:14px}td{padding:0}button{font:inherit;display:block;width:100%;padding:5px 0;border:2px solid transparent;border-radius:5px;color:#092e39;cursor:pointer}button[aria-pressed=true]{border:2px solid #8d3210;box-shadow:inset 0 0 0 1px white}button:hover{outline:1px solid #2f5563}tr.group>*{border-top:5px solid white}svg{display:block;width:100%}text{font:14px system-ui;fill:#485f70}strong{color:#086258;font-size:17px}.badge{padding:4px 10px;border-radius:6px;background:#e4f2ee;color:#0f6053}@media(max-width:610px){main{padding:10px}section{padding:10px}table{font-size:14px;border-spacing:2px}th{font-size:12px}h1{font-size:23px}}@media print{section{break-inside:avoid}}
</style><main>
<small>2026-12-17　/　MetaX49 · C550 物理 5 号卡　/　Qwen3-8B BF16 · TP1</small>
<h1>缓存命中后，追加 token 的整批前向耗时</h1>
<div class="flex"><span class="badge" id="check"></span><span>48 组 · 每种模式预热 20 次，正式计时 100 次</span></div>
<section><div class="flex"><label>模式　<select id="mode"><option value="prefill">前向，跳过采样</option><option value="sample">前向含贪心采样</option></select></label><label>指标　<select id="metric"><option value="median_ms">中位数</option><option value="mean_ms">平均值</option><option value="p95_ms">P95</option><option value="min_ms">最小值</option><option value="max_ms">最大值</option></select></label></div>
<p class="help">单位为毫秒。列标题为每条请求新增的 token 数，颜色越深，整批耗时越长。点击数值查看 100 次记录。</p>
<table><thead><tr><th>前缀</th><th>批量</th><th>+16</th><th>+32</th><th>+48</th><th>+64</th></tr></thead><tbody id="grid"></tbody></table></section>
<section><h2 id="title"></h2><div class="flex" id="summary"></div><svg viewBox="0 0 910 190" id="series" role="img" aria-label="100 次整批前向延迟，单位毫秒"></svg><p id="validation" class="help"></p></section>
<p class="help">每条请求用独立的 KV 块，块长 256。只写入固定后缀，计时不含前缀构建、分词、请求排队、网络或输出回读。使用同步后的整批墙钟时间，包含模型引擎调用和设备同步开销。两种模式分轮测量，耗时差不能直接当成采样成本。</p>
</main>
<script>
const rows=/*BENCH*/, $=key=>document.getElementById(key), fmt=x=>x.toFixed(2);
const hits=[512,1024,2048],lefts=[16,32,48,64];let selected=0;
$('check').textContent='首 token 一致 '+rows.reduce((n,r)=>n+r.matches,0)+' / '+rows.reduce((n,r)=>n+r.bs,0);
function render(){
 const mode=$('mode').value,key=$('metric').value;
 const all=rows.map(r=>r[mode][key]),low=Math.min(...all),high=Math.max(...all);
 let grid='';
 for(const h of hits) for(let b=1;b<=4;b++){
  grid+='<tr class="'+(b===1?'group':'')+'">'+(b===1?'<th rowspan="4">'+h+'</th>':'')+'<th>'+b+'</th>';
  for(const l of lefts){
   const i=rows.findIndex(r=>r.hit===h&&r.bs===b&&r.left===l),v=all[i],t=(v-low)/(high-low);
   grid+='<td><button aria-label="前缀 '+h+' 批量 '+b+' 新增 '+l+'，'+fmt(v)+' 毫秒" aria-pressed="'+(i===selected)+'" onclick="selected='+i+';render()" style="background:hsl(172,43%,'+(96-62*t)+'%);color:'+(t>.72?'#fff':'#092e39')+'">'+fmt(v)+'</button></td>';
  }
  grid+='</tr>';
 }
 $('grid').innerHTML=grid;
 const r=rows[selected],m=r[mode];
 $('title').textContent='前缀 '+r.hit+' + '+r.left+'　·　批量 '+r.bs+'　·　共计算 '+r.new_tokens+' 个新 token';
 $('summary').innerHTML=[['中位数',m.median_ms],['平均值',m.mean_ms],['P95',m.p95_ms],['最小',m.min_ms],['最大',m.max_ms]].map(x=>'<span>'+x[0]+' <strong>'+fmt(x[1])+'</strong> ms</span>').join('');
 const lim=Math.ceil(m.max_ms*1.07),base=Math.floor(m.min_ms*.96),y=x=>150-122*(x-base)/(lim-base);
 let lines='';
 for(const f of [0,.5,1]){
  const v=base+(lim-base)*f;
  lines+='<path d="M57 '+y(v)+'h825" stroke="#d6e2e5"/><text x="48" y="'+(y(v)+4)+'" text-anchor="end">'+v+'</text>';
 }
 for(const i of [1,20,40,60,80,100])lines+='<text x="'+(57+(i-1)*825/99)+'" y="176" text-anchor="middle">'+i+'</text>';
 lines+='<path d="M57 '+y(m.median_ms)+'h825" stroke="#96541e" stroke-dasharray="4 4"/><polyline fill="none" stroke="#00726b" stroke-width="2" points="'+m.ms.map((v,i)=>[57+i*825/99,y(v)].join(',')).join(' ')+'"/>';
 $('series').innerHTML=lines+m.ms.map((v,i)=>'<circle cx="'+(57+i*825/99)+'" cy="'+y(v)+'" r="3" fill="#00726b"><title>第 '+(i+1)+' 次 · '+v.toFixed(4)+' ms</title></circle>').join('');
 $('validation').textContent='完整前向首 token ID　'+r.reference.join(' / ')+'　　增量前向首 token ID　'+r.last.join(' / ')+'　　计时前后'+(r.stable?'一致':'不一致');
}
$('metric').onchange=render;$('mode').onchange=render;render();
</script></html>

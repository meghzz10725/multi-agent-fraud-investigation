"use strict";
const $=id=>document.getElementById(id);
const el=(tag,cls,text)=>{const n=document.createElement(tag);if(cls)n.className=cls;if(text!==undefined)n.textContent=text;return n};
let offset=0,selected="",latest=null,llmEnabled=false,request=0,llmBusy=false;
const fmt=n=>Number(n).toFixed(3),pct=n=>(Number(n)*100).toFixed(1)+"%";
async function api(url,opts){let r=await fetch(url,opts);if(!r.ok){let body=await r.json().catch(()=>({}));throw Error(typeof body.detail==="string"?body.detail:"Request failed ("+r.status+")")}return r.json()}
function status(t,err=false){$("status").textContent=t;$("status").className="status"+(err?" error":"")}
async function queue(){
 try{let q=await api("/cases?limit=15&offset="+offset+"&search="+encodeURIComponent($("search").value.trim()));
 $("queue").replaceChildren();$("queueCount").textContent=q.length+" shown";$("pageNo").textContent=Math.floor(offset/15)+1;
 q.forEach(x=>{const b=el("button","queue-item"+(x.tx_id===selected?" active":""));b.type="button";let info=el("div");info.append(el("strong","",x.tx_id),el("small","",x.account_id+" · "+x.device_id));b.append(info,el("b","",x.amount.toFixed(2)));b.onclick=()=>{$("tx").value=x.tx_id;investigate()};$("queue").append(b)});
 if(!q.length)$("queue").append(el("p","muted","No matching transactions."));
 $("prev").disabled=!offset;$("next").disabled=q.length<15;
 }catch(e){$("queue").replaceChildren(el("p","error",e.message))}
}
function metric(label,value,sub,flag=false,score=null){
 const m=el("div","panel metric");m.append(el("div","label",label),el("strong",flag?"flag":"",value),el("div","sub",sub));
 if(score!==null){let tr=el("div","track"),f=el("div","fill");f.style.width=Math.max(0,Math.min(100,score*100))+"%";tr.append(f);m.append(tr)}return m;
}
function graph(r){
 const box=$("graph"),g=r.graph.view;box.replaceChildren();const NS="http://www.w3.org/2000/svg",svg=document.createElementNS(NS,"svg");svg.setAttribute("viewBox","0 0 480 245");svg.setAttribute("role","img");svg.setAttribute("aria-label","As-of transaction network");
 const create=(name,attrs)=>{const n=document.createElementNS(NS,name);Object.entries(attrs).forEach(([k,v])=>n.setAttribute(k,String(v)));return n};
 const colors={transaction:"#6b82b5",account_id:"#d5a559",device_id:"#a58bd0",merchant_id:"#78b6c9"};
 // Deterministic circular layout, current case at the center.
 const others=g.nodes.filter(n=>n.id!==r.tx_id),pos=new Map([[r.tx_id,[240,122]]]);
 others.forEach((n,i)=>{const a=i*2*Math.PI/Math.max(others.length,1);pos.set(n.id,[240+195*Math.cos(a),122+94*Math.sin(a)])});
 g.edges.forEach(e=>{let a=pos.get(e.source),b=pos.get(e.target);if(a&&b)svg.append(create("line",{x1:a[0],y1:a[1],x2:b[0],y2:b[1],stroke:"#a6bac6","stroke-width":1,opacity:.6}))});
 g.nodes.forEach(n=>{let [x,y]=pos.get(n.id);let focal=n.id===r.tx_id;let c=create("circle",{cx:x,cy:y,r:focal?10:5.5,fill:focal?"#16a697":colors[n.kind]||"#64748b",stroke:"#fff","stroke-width":1});let tt=create("title",{});tt.textContent=n.id+" · "+n.kind;c.append(tt);svg.append(c);if(focal||others.length<=16){let t=create("text",{x,y:y+16,"text-anchor":"middle","font-size":focal?10:8,fill:"#405765"});t.textContent=n.id;svg.append(t)}});
 box.append(svg);$("graphStats").textContent=r.graph.nodes+" nodes · "+r.graph.edges+" links";$("graphNote").textContent=g.nodes.length+" displayed · "+r.graph.prior_linked_account_count+" prior linked accounts · as-of event "+r.transaction.seq;
}
function render(r){
 latest=r;$("report").hidden=false;$("export").disabled=false;updateLiveButton();$("llmnotes").replaceChildren();
 $("metrics").replaceChildren(metric("Risk score",pct(r.risk.score),"Threshold "+pct(r.risk.threshold),r.risk.review_flag,r.risk.score),metric("Amount",r.transaction.amount.toFixed(2),"Synthetic currency units"),metric("Review priority",r.risk.review_flag?"Prioritize":"Routine","Human review required",r.risk.review_flag));
 graph(r);$("drivers").replaceChildren();
 r.risk.sensitivity.forEach(d=>{let row=el("div","driver"),label=el("div","driver-label");label.append(el("span","",d.feature.replaceAll("_"," ")),el("b","",(d.score_delta>=0?"+":"")+fmt(d.score_delta)));let tr=el("div","track"),f=el("div","fill "+(d.score_delta>=0?"positive":"negative"));f.style.width=Math.min(100,Math.abs(d.score_delta)*100)+"%";tr.append(f);row.append(label,tr);$("drivers").append(row)});
 $("facts").replaceChildren();for(const [name,value] of [["Account",r.transaction.account_id],["Device",r.transaction.device_id],["Merchant",r.transaction.merchant_id],["Prior transactions",r.transaction.prior_tx_count]]){let d=el("div");d.append(el("small","",name),el("strong","",value));$("facts").append(d)}
 $("policyMethod").textContent=r.retrieval_mode;$("policies").replaceChildren();r.policies.forEach(p=>{let d=el("div","policy");d.append(el("strong","",p.id+" · "+p.title),el("p","",p.text));(p.evidence_paths||[]).forEach(path=>d.append(el("span","path",path.join(" → "))));$("policies").append(d)});
 $("notes").replaceChildren();r.investigator.notes.forEach(n=>{let d=el("div","note");d.append(el("small","",n.citation||(n.citations||[]).join(" · ")),el("p","",n.text));$("notes").append(d)});
}
async function investigate(){let seq=++request,id=$("tx").value.trim().toUpperCase();if(!id){status("Enter a transaction ID.",true);return}selected=id;status("Investigating "+id+"…");$("run").disabled=true;$("llm").disabled=true;$("export").disabled=true;
 try{let r=await api("/investigations/"+encodeURIComponent(id)+"?retrieval="+$("retrieval").value+"&investigator="+$("investigator").value);if(seq!==request)return;render(r);status("Investigation complete · "+r.risk.model+" · "+r.evidence_ids.length+" cited evidence IDs");queue()}
 catch(e){if(seq===request){$("report").hidden=true;latest=null;status(e.message,true)}}finally{if(seq===request){$("run").disabled=false;updateLiveButton()}}
}
function updateLiveButton(){
 $("llmAccess").hidden=!llmEnabled;
 $("llmToken").disabled=llmBusy;
 $("llm").disabled=!llmEnabled||llmBusy||!latest||$("run").disabled;
 $("llmHint").textContent=!llmEnabled?"Live provider disabled on this server. Offline investigation remains available.":
 llmBusy?"A live investigation is running. Requests are deliberately paced.":latest?
 "Uses the displayed case, "+latest.retrieval_mode+" retrieval and "+latest.investigator.mode+" mode. Enter your private access code; allow several minutes.":"";
}
function renderLive(d){
 const box=$("llmnotes");box.replaceChildren();const ok=d.selection?.valid===true&&d.output_mode==="model_selected";
 let banner=el("div",ok?"live-banner":"warning");
 banner.append(el("strong","",ok?"Validated LLM evidence selection":"Deterministic fallback — not a successful LLM selection"),
 el("p","muted",d.context.model_requested+" · "+d.context.mode+" · "+d.context.retrieval));
 if(!ok)banner.append(el("p","","Reason: "+(d.selection?.reason||"unknown")));
 box.append(banner);
 const check=d.citation_check||{}, stages=Object.entries(d.multi_agent_notes||{}), totals=stages.length?
 stages.map(([,x])=>x.token_usage).filter(Boolean):[d.reported_token_usage].filter(Boolean);
 let tokens=totals.length?totals.reduce((a,b)=>a+(b.total_tokens||0),0):null;
 let summary=el("div","live-facts");
 summary.append(el("div","", "Cited evidence: "+(check.cited||[]).length),
 el("div","","Missing: "+(check.missing||[]).length),
 el("div","","Unknown: "+(check.unknown||[]).length),
 el("div","","Reported tokens: "+(tokens===null?"Unavailable":tokens.toLocaleString())));
 box.append(summary);
 if(stages.length){
 let group=el("div","stage-list");
 const names={risk_note:"Risk specialist",graph_note:"Graph specialist",policy_note:"Policy specialist",summary:"Synthesis"};
 for(const [name,stage] of stages){
 let line=el("div","stage-row");line.append(el("span","",names[name]||name),el("strong",stage.selection?.valid?"stage-ok":"error",stage.selection?.valid?"Validated":"Invalid"));
 group.append(line,el("p","muted",(stage.tool_calls||[]).join(", ")||"Synthesis only"));
 }box.append(group);
 }
 for(const n of d.grounded_notes||[]){let row=el("div","note");row.append(el("small","",n.claim_id||n.evidence_id),el("p","",n.text));box.append(row)}
 box.append(el("p","muted",d.warning||"Synthetic evidence only. Citations are not independent factual verification."));
 let details=el("details","raw-json");details.append(el("summary","","View raw audit JSON"),el("pre","",JSON.stringify(d,null,2)));box.append(details);
}
function liveBenchmark(data){
 const panel=el("article","panel live-benchmark");panel.append(el("h3","","Live LLM comparison"));
 if(!data){panel.append(el("p","muted","No saved live benchmark. Run evaluate-llm to populate this section."));return panel}
 panel.append(el("p","muted",(data.model_requested||"Unknown model")+" · "+data.cases+" planned held-out cases · "+data.status+" · "+(data.config?.min_request_interval_s??"Unknown")+" s request spacing"));
 let wrap=el("div","table-wrap"),table=el("table"),header=el("tr");
 ["Mode","Valid selections","Completed","Avg. tokens","Avg. elapsed","Rate-limited attempts"].forEach(x=>header.append(el("th","",x)));table.append(header);
 for(const mode of ["single","multi"]){
 const stats=data.mode_summary?.[mode]||{},rows=(data.runs||[]).filter(r=>r.mode===mode&&r.ok),tokens=rows.map(r=>r.tokens?.total_tokens).filter(Number.isFinite),times=rows.map(r=>r.latency_ms).filter(Number.isFinite);
 const mean=x=>x.length?x.reduce((a,b)=>a+b,0)/x.length:null;
 const t=mean(tokens),ms=mean(times),row=el("tr");
 [mode,(stats.grounded_selections??0)+"/"+(stats.planned??data.cases),(stats.successes??0)+"/"+(stats.planned??data.cases),t===null?"—":Math.round(t).toLocaleString(),ms===null?"—":(ms/1000).toFixed(2)+" s",stats.rate_limited_attempts??0].forEach(x=>row.append(el("td","",x)));
 table.append(row);
 }wrap.append(table);panel.append(wrap);
 const ok=(data.runs||[]).filter(r=>r.ok),tool=ok.filter(r=>Number.isFinite(r.required_tool_coverage)),cit=ok.filter(r=>Number.isFinite(r.citation_coverage));
 if(tool.length&&cit.length)panel.append(el("p","","Successful runs — mean required tool coverage "+pct(tool.reduce((a,b)=>a+b.required_tool_coverage,0)/tool.length)+" · mean citation coverage "+pct(cit.reduce((a,b)=>a+b.citation_coverage,0)/cit.length)));
 panel.append(el("p","muted","Saved experiment, not a new API call. Token and elapsed averages use successful runs with reported values. Elapsed time includes intentional pacing and possible retries. Citation coverage is not factual entailment; synthetic data only."));
 return panel;
}
function bars(title,data){let panel=el("article","panel");panel.append(el("h3","",title));let list=el("div","benchmark-bar");list.style.marginTop="14px";Object.entries(data).forEach(([k,v])=>{let row=el("div","benchline");let track=el("div","track"),fill=el("div","fill");fill.style.width=Math.max(0,Math.min(100,v*100))+"%";track.append(fill);row.append(el("span","",k.replaceAll("_"," ")),track,el("strong","",pct(v)));list.append(row)});panel.append(list);return panel}
async function benchmarks(){let mount=$("benchContent");mount.replaceChildren();try{let data=await api("/benchmarks");if(!data.ml||!data.workflow){$("benchStatus").textContent="Run prepare and evaluate to generate benchmark results.";return}
 let ml=data.ml,w=data.workflow;$("benchStatus").textContent="";
 let metrics=el("div","metrics");metrics.append(metric("Transactions",ml.n.toLocaleString(),"Seed "+ml.seed),metric("Held-out AP",fmt(ml.models[ml.selected].test.average_precision),ml.selected),metric("Graph consistency",pct(w.as_of_graph_consistency),w.cases+" held-out cases"));mount.append(metrics);
 let panel=el("article","panel");panel.append(el("h3","","Model comparison · held-out test"));let wrap=el("div","table-wrap"),table=el("table"),tr=el("tr");["Model","AP","ROC-AUC","Precision","Recall","F1"].forEach(v=>tr.append(el("th","",v)));table.append(tr);
 Object.entries(ml.models).forEach(([k,v])=>{let row=el("tr",k===ml.selected?"selected":"");row.append(el("td","",k));["average_precision","roc_auc","precision","recall","f1"].forEach(z=>row.append(el("td","",fmt(v.test[z]))));table.append(row)});wrap.append(table);panel.append(wrap,el("p","muted","Model chosen on validation average precision, threshold tuned on validation F1."));mount.append(panel);
 let grid=el("div","bench-grid");grid.append(bars("Retrieval recall@2 · "+w.retrieval_queries+" curated queries",Object.fromEntries(Object.entries(w.retrieval).map(([k,v])=>[k,v.recall_at_2]))),bars("Case policy target coverage",w.policy_ablation));mount.append(grid);
 let p=el("article","panel");p.append(el("h3","","Controller comparison · offline"),el("p","muted","Same evidence and tools; these are deterministic controllers, not LLM quality results."));Object.entries(w.offline_agent_comparison).forEach(([k,v])=>p.append(el("p","",k+" · "+pct(v.mean_evidence_coverage)+" coverage · "+v.p50_ms.toFixed(1)+" ms median · "+v.mean_tool_calls+" calls")));p.append(el("p","muted",w.limitations));mount.append(p,liveBenchmark(data.llm))
 }catch(e){$("benchStatus").textContent=e.message}}
document.querySelectorAll(".nav[data-tab]").forEach(b=>b.onclick=()=>{document.querySelectorAll(".nav[data-tab]").forEach(n=>n.classList.toggle("active",n===b));$("cases").hidden=b.dataset.tab!=="cases";$("bench").hidden=b.dataset.tab!=="bench";$("heading").textContent=b.dataset.tab==="cases"?"Investigations":"Experiments";if(b.dataset.tab==="bench")benchmarks()});
$("searchform").onsubmit=e=>{e.preventDefault();offset=0;queue()};$("prev").onclick=()=>{offset=Math.max(0,offset-15);queue()};$("next").onclick=()=>{offset+=15;queue()};$("run").onclick=investigate;$("tx").onkeydown=e=>{if(e.key==="Enter")investigate()};$("export").onclick=()=>{if(!latest)return;const url=URL.createObjectURL(new Blob([JSON.stringify(latest,null,2)],{type:"application/json"}));let a=document.createElement("a");a.href=url;a.download=latest.tx_id+"-investigation.json";a.click();URL.revokeObjectURL(url)};
$("llm").onclick=async()=>{
 if(!latest||!llmEnabled||llmBusy||$("run").disabled)return;
 const token=$("llmToken").value;
 if(!token){$("llmnotes").textContent="Enter the private demo access code.";return}
 $("llmToken").value="";
 const base=latest,seq=request,id=base.tx_id,mode=base.investigator.mode,retrieval=base.retrieval_mode;
 llmBusy=true;delete base.live_llm;updateLiveButton();
 const began=Date.now(),tick=()=>{if(latest===base&&request===seq)$("llmnotes").textContent="Calling provider · "+Math.floor((Date.now()-began)/1000)+"s elapsed. Request pacing is intentional."};
 tick();const timer=setInterval(tick,1000);
 try{let d=await api("/investigations/"+encodeURIComponent(id)+"/llm?mode="+encodeURIComponent(mode)+"&retrieval="+encodeURIComponent(retrieval),{method:"POST",headers:{"X-Demo-Token":token}});
 if(latest===base&&request===seq){base.live_llm=d;renderLive(d)}
 }catch(e){if(latest===base&&request===seq)$("llmnotes").replaceChildren(el("p","error",e.message))}
 finally{clearInterval(timer);llmBusy=false;updateLiveButton()}
};
(async()=>{try{let h=await api("/health");llmEnabled=h.llm_enabled;$("system").textContent=h.ready?"Backend online":"Prepare data first";if(!h.ready){status("Run the prepare command before investigating.",true);return}await queue();if($("queue").firstChild){let rows=await api("/cases?limit=1");if(rows.length)$("tx").value=rows[0].tx_id}await investigate()}catch(e){status(e.message,true);$("system").textContent="Backend unavailable"}})();

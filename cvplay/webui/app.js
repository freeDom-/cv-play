"use strict";
const $=id=>document.getElementById(id);
let token="";
const supplied=new URLSearchParams(location.hash.slice(1)).get("token");
try {
    if(supplied){sessionStorage.setItem("cvplay-token",supplied);}
    token=supplied||sessionStorage.getItem("cvplay-token")||"";
} catch (_) { token=supplied||""; }
if(location.hash)history.replaceState(null,"",location.pathname);
let games=[],selected=null,diagnostic=null,selectionGeneration=0,profilesGeneration=0,managedProfiles=[];
const notice=text=>{$("notice").textContent=text;};
async function api(path,body){
    const headers={"Authorization":"Bearer "+token};
    const options={headers,cache:"no-store"};
    if(body!==undefined){options.method="POST";headers["Content-Type"]="application/json";options.body=JSON.stringify(body);}
    const response=await fetch("/api/v1/"+path,options);
    const data=await response.json();
    if(!response.ok)throw Error(data.error||"Request failed");
    return data;
}
function guard(fn){return async event=>{if(event)event.preventDefault();try{await fn(event);}catch(error){notice(error.message);}};}
function showPage(name){
    document.querySelectorAll(".page").forEach(el=>{el.hidden=el.id!==name;});
    document.querySelectorAll("nav button").forEach(el=>{el.classList.toggle("selected",el.dataset.page===name);});
    if(name==="training")guard(refreshTraining)();
    if(name==="live")guard(refreshLive)();
    if(name==="knowledge")guard(refreshKnowledge)();
    if(name==="diagnostics")guard(refreshResources)();
}
document.querySelectorAll("nav button").forEach(el=>el.addEventListener("click",()=>showPage(el.dataset.page)));
const nativeGame=game=>games.some(g=>g.id===game&&g.native);
function split(id){return $(id).value.split(",").map(x=>x.trim()).filter(Boolean);}
function gameChanged(){
    const game=games.find(g=>g.id===$("game").value);
    $("native-options").hidden=!game||!game.native;
    $("scope").textContent=game?(game.native?"Choose only the controls authorized for this offline game.":JSON.stringify(game.capabilities)):"";
}
$("game").addEventListener("change",gameChanged);
async function loadProfiles(){
    const generation=++profilesGeneration;
    const [rows,archived]=await Promise.all([api("profiles"),api("profiles/archived")]);
    if(generation!==profilesGeneration)return;
    managedProfiles=rows;
    if(selected&&!rows.some(row=>row.id===selected.id)){
        selected=null;selectionGeneration++;resetDiscovery();$("profile-detail").hidden=true;
    }
    const removed=$("archived-profiles");removed.replaceChildren();
    if(!archived.length)removed.textContent="No removed profiles.";
    for(const row of archived){
        const button=document.createElement("button");button.type="button";button.className="secondary";
        button.textContent="Restore "+row.label+" · "+row.game;
        button.addEventListener("click",guard(async()=>{
            button.disabled=true;
            try{await api("profiles/"+row.id+"/restore",{});await loadProfiles();await selectProfile(row.id);notice("Profile restored");}
            finally{button.disabled=false;}
        }));
        removed.append(button);
    }
    const knowledgeSelect=$("knowledge-profile"),knowledgePrevious=knowledgeSelect.value;knowledgeSelect.replaceChildren();
    for(const row of rows){const option=document.createElement("option");option.value=row.id;option.textContent=row.label+" · "+row.game;knowledgeSelect.append(option);}
    if([...knowledgeSelect.options].some(o=>o.value===knowledgePrevious))knowledgeSelect.value=knowledgePrevious;
    const container=$("profiles");container.replaceChildren();
    const liveSelect=$("live-profile"),livePrevious=liveSelect.value;liveSelect.replaceChildren();
    for(const row of rows){const option=document.createElement("option");option.value=row.id;option.textContent=row.label+" · "+row.game;liveSelect.append(option);}
    if([...liveSelect.options].some(o=>o.value===livePrevious))liveSelect.value=livePrevious;
    const select=$("training-profile");const previous=select.value;select.replaceChildren();
    for(const row of rows.filter(r=>!nativeGame(r.game))){const option=document.createElement("option");option.value=row.id;option.textContent=row.label+" · "+row.game;select.append(option);}
    if([...select.options].some(o=>o.value===previous))select.value=previous;
    if(!rows.length){container.textContent="No profiles yet. Create one to begin.";}
    for(const row of rows){
        const button=document.createElement("button");button.type="button";button.className="profile";
        const title=document.createElement("strong");title.textContent=row.label;
        const game=document.createElement("small");game.textContent=row.game;
        button.append(title,game);button.addEventListener("click",guard(()=>selectProfile(row.id)));
        container.append(button);
    }
}
let discoveryGeneration=0,modelProbeJob=null,modelProbeStarting=false;
const probeStatus=()=>{$("test-model").disabled=!selected?.model||!!modelProbeJob||modelProbeStarting;};
function resetDiscovery(){
    discoveryGeneration++;
    $("discovered-models").replaceChildren(new Option("Refresh models to list IDs",""));
    $("discovered-models").disabled=true;
    $("discover-models").disabled=false;
    $("model-discovery-status").textContent="Discovery sends only an authorized model-list request, not screenshots.";
}
$("endpoint").addEventListener("input",resetDiscovery);
$("discovered-models").addEventListener("change",()=>{
    if($("discovered-models").value)$("model").value=$("discovered-models").value;
});
$("discover-models").addEventListener("click",guard(async()=>{
    if(!selected)return;
    const id=selected.id,endpoint=$("endpoint").value;
    if(!endpoint)throw Error("Enter an API base URL first.");
    if(!window.confirm("Send an authenticated model-list request to "+endpoint+"? No screenshots will be sent."))return;
    resetDiscovery();
    const generation=discoveryGeneration;
    $("discover-models").disabled=true;
    $("model-discovery-status").textContent="Requesting model list…";
    try{
        const result=await api("profiles/"+id+"/models",{endpoint,authorize:true});
        if(generation!==discoveryGeneration||selected?.id!==id||$("endpoint").value!==endpoint)return;
        for(const model of result.models)$("discovered-models").append(new Option(model,model));
        $("discovered-models").disabled=!result.models.length;
        $("model-discovery-status").textContent=result.models.length+" model IDs returned. Select one or enter an ID manually.";
    }catch(error){
        if(generation===discoveryGeneration)$("model-discovery-status").textContent=error.message;
    }finally{
        if(generation===discoveryGeneration)$("discover-models").disabled=false;
    }
}));
async function selectProfile(id){
    const generation=++selectionGeneration;
    resetDiscovery();selected=null;$("profile-detail").hidden=true;probeStatus();
    const row=await api("profiles/"+id);if(generation!==selectionGeneration)return;selected=row;
    $("profile-detail").hidden=false;$("profile-title").textContent=row.label;
    $("profile-game").textContent=row.game;$("profile-scope").textContent=JSON.stringify(row.capabilities,null,2);
    $("endpoint").value=row.model?.endpoint||"";$("model").value=row.model?.model||"";
    $("reasoning-effort").value=row.model?.reasoning_effort||"auto";$("reasoning-backend").value=row.model?.reasoning_backend||"auto";
    $("model-probe-result").textContent="";$("model-probe-status").textContent="Tests send synthetic color images only, never game screenshots.";probeStatus();
}
$("refresh").addEventListener("click",guard(loadProfiles));
$("archive-profile").addEventListener("click",guard(async()=>{
    if(!selected)return;
    const row=selected;
    if(!window.confirm('Remove profile "'+row.label+'"? Recordings and knowledge will be retained and can be restored.'))return;
    $("archive-profile").disabled=true;
    try{
        await api("profiles/"+row.id+"/archive",{label:row.label});
        await loadProfiles();notice("Profile removed; its data was retained");
    }finally{$("archive-profile").disabled=false;}
}));
$("create-profile").addEventListener("submit",guard(async()=>{
    const game=$("game").value;
    const row=await api("profiles",{label:$("label").value,game,capabilities:nativeGame(game)?{keys:split("keys"),extended:split("actions"),buttons:split("buttons")}:null});
    $("label").value="";await loadProfiles();await selectProfile(row.id);notice("Profile created");
}));
$("model-form").addEventListener("submit",guard(async()=>{
    if(!selected)return;
    const id=selected.id;
    const row=await api("profiles/"+id+"/model",{model:{endpoint:$("endpoint").value,model:$("model").value,reasoning_effort:$("reasoning-effort").value,reasoning_backend:$("reasoning-backend").value}});
    if(selected?.id===id)selected=row;
    await loadProfiles();probeStatus();
    notice("Model settings saved; no network request sent");
}));
$("test-model").addEventListener("click",guard(async()=>{
    if(!selected?.model||modelProbeJob||modelProbeStarting)return;
    const id=selected.id,target=selected.model;
    if(!window.confirm("Test saved model "+target.model+" at "+target.endpoint+" using synthetic color images? No game screenshots will be sent."))return;
    modelProbeStarting=true;probeStatus();
    $("model-probe-status").textContent="Starting synthetic model check…";$("model-probe-result").textContent="";
    try{
        const job=await api("profiles/"+id+"/model-check",{authorize:true,model_target:target});
        modelProbeJob=job.id;
        async function poll(){
            try{
                const row=await api("jobs/"+job.id);
                if(row.state==="running"){setTimeout(poll,500);return;}
                modelProbeJob=null;probeStatus();
                if(selected?.id!==id||JSON.stringify(selected.model)!==JSON.stringify(target))return;
                $("model-probe-status").textContent=row.state==="complete"?"Synthetic model check complete":"Synthetic model check failed";
                $("model-probe-result").textContent=JSON.stringify({result:row.result,error:row.error,error_detail:row.error_detail},null,2);
            }catch(error){
                if(selected?.id===id)$("model-probe-status").textContent="Model check status unavailable";
                setTimeout(poll,1000);
            }
        }
        await poll();
    }catch(error){
        $("model-probe-status").textContent=error.message;
    }finally{modelProbeStarting=false;probeStatus();}
}));
$("clear-model").addEventListener("click",guard(async()=>{
    if(!selected)return;
    const id=selected.id;await api("profiles/"+id+"/model",{model:null});
    await loadProfiles();if(selected?.id===id)await selectProfile(id);notice("Model settings cleared");
}));
$("capture").addEventListener("click",guard(async()=>{
    const row=await api("diagnostics/capture",{frames:20,interval_ms:50});
    diagnostic=row.id;$("capture").disabled=true;$("cancel").disabled=false;
    await pollDiagnostic();
}));
$("cancel").addEventListener("click",guard(async()=>{if(diagnostic)await api("jobs/"+diagnostic+"/cancel",{});}));
async function pollDiagnostic(){
    if(!diagnostic)return;
    try{
        const row=await api("jobs/"+diagnostic);
        $("diagnostic-result").textContent=JSON.stringify(row,null,2);
        if(row.state==="running"){setTimeout(pollDiagnostic,300);return;}
    }catch(error){notice(error.message);}
    diagnostic=null;$("capture").disabled=false;$("cancel").disabled=true;
}
async function init(){
    try{
        const status=await api("status");$("connection").textContent="Local session";$("version").textContent="v"+status.version;
        games=await api("games");
        for(const game of games){const option=document.createElement("option");option.value=game.id;option.textContent=game.id;$("game").append(option);}
        gameChanged();await loadProfiles();
    }catch(error){$("connection").textContent="Disconnected";notice("Open the tokenized URL printed by cv-play serve. "+error.message);}
}
init();

let trainingJob=null,learningRun=null,qualificationRun=null,activeRun=null,activeJob=null,researchRun=null,researchJob=null,researchReport=null,referenceRun=null,transferRun=null,learningValidationRun=null,conversionValidationRun=null,trainingTimer=null,trainingGeneration=0;
function jobButton(title,detail,fn){
    const button=document.createElement("button");button.type="button";button.className="job-row";
    const text=document.createElement("span");text.textContent=title;
    const small=document.createElement("small");small.textContent=detail;
    button.append(text,small);button.addEventListener("click",guard(fn));return button;
}
async function refreshTraining(){
    const generation=++trainingGeneration;
    clearTimeout(trainingTimer);
    const profile=$("training-profile").value;
    const jobs=profile?await api("profiles/"+profile+"/training"):[];
    const runs=await api("learning");
    const qualifications=await api("qualification");
    const activeRuns=await api("active-learning");
    const researchRuns=await api("research");
    const referenceRuns=await api("reference-validation");
    const transferRuns=await api("transfer-validation");
    const learningValidationRuns=await api("learning-validation");
    const conversionValidationRuns=await api("conversion-validation");
    if(generation!==trainingGeneration)return;
    const list=$("training-jobs");list.replaceChildren();
    if(!jobs.length)list.textContent=profile?"No jobs yet.":"Create an offline game profile first.";
    $("training-form").querySelector("button").disabled=!profile;
    for(const row of jobs)list.append(jobButton(row.spec.explorer+" · "+row.completed+"/"+row.spec.iterations,row.state,async()=>{trainingJob={profile,id:row.id};await refreshTraining();}));
    const learning=$("learning-runs");learning.replaceChildren();
    if(!runs.length)learning.textContent="No learning runs yet.";
    for(const row of runs)learning.append(jobButton(row.spec.algorithm,row.state,async()=>{learningRun=row.id;await refreshTraining();}));
    const qualificationList=$("qualification-runs");qualificationList.replaceChildren();
    if(!qualifications.length)qualificationList.textContent="No qualification runs yet.";
    for(const row of qualifications)qualificationList.append(jobButton("Adaptive · "+row.completed+"/"+row.total,row.state,async()=>{qualificationRun=row.id;await refreshTraining();}));
    const activeList=$("active-runs");activeList.replaceChildren();
    $("active-availability").textContent=activeRuns.available?"Optional neural package detected; CPU runtime checked before training.":"Install cv-play[neural] to enable active learning.";
    if(!activeRuns.runs.length)activeList.textContent="No active learning runs yet.";
    for(const row of activeRuns.runs){
        const button=jobButton("Active · "+(row.completed??"?")+"/"+(row.total??"?"),row.state,async()=>{
            activeJob=null;$("active-cancel").disabled=true;activeRun=row.id;await refreshTraining();
        });
        button.disabled=row.state==="unavailable";
        activeList.append(button);
    }
    if(!activeRuns.runs.some(row=>row.id===activeRun&&row.state!=="unavailable"))activeRun=null;
    const researchList=$("research-runs");researchList.replaceChildren();
    $("research-availability").textContent=researchRuns.available?"Optional CPU neural runtime detected.":"Install cv-play[neural] to enable research experiments.";
    if(!researchRuns.runs.length)researchList.textContent="No research runs yet.";
    for(const row of researchRuns.runs){
        const button=jobButton((row.game||"Research")+" · "+(row.algorithm||"")+" · "+(row.completed??"?")+"/"+(row.total??"?"),row.state,async()=>{
            researchJob=null;researchRun=row.id;researchReport=null;$("research-compare").value="";await refreshTraining();
        });
        button.disabled=row.state==="unavailable";researchList.append(button);
    }
    if(!researchRuns.runs.some(row=>row.id===researchRun&&row.state!=="unavailable"))researchRun=null;
    const active=(await api("status")).active_job;
    if(generation!==trainingGeneration)return;
    $("active-create").disabled=!activeRuns.available||!!active;
    if(trainingJob?.profile!==profile)trainingJob=null;
    $("training-detail").hidden=!trainingJob;
    if(trainingJob){
        const row=await api("profiles/"+profile+"/training/"+trainingJob.id);
        if(generation!==trainingGeneration)return;
        $("training-state").textContent=row.state+" · "+row.completed+" / "+row.spec.iterations+(row.request?" · "+row.request+" requested":"");
        $("training-progress").max=row.spec.iterations;$("training-progress").value=row.completed;
        $("training-start").disabled=!!active||!["queued","paused"].includes(row.state);
        $("training-pause").disabled=!["running","queued"].includes(row.state);
        $("training-cancel").disabled=["complete","cancelled"].includes(row.state);
        $("training-result").textContent=JSON.stringify(row.results,null,2);
    }
    $("learning-detail").hidden=!learningRun;
    if(learningRun){
        const row=await api("learning/"+learningRun);
        if(generation!==trainingGeneration)return;
        $("learning-state").textContent=row.spec.algorithm+" · "+row.game+" · "+row.state;
        $("learning-advance").disabled=!!active||!["created","trained"].includes(row.state);
        $("learning-holdout").disabled=!!active||row.state!=="accepted";
        $("learning-result").textContent=JSON.stringify(row,null,2);
    }
    $("qualification-detail").hidden=!qualificationRun;
    if(qualificationRun){
        const row=await api("qualification/"+qualificationRun);
        if(generation!==trainingGeneration)return;
        $("qualification-state").textContent=row.state+" · "+row.completed+" / "+row.total+(row.qualified_games===null?"":" · "+row.qualified_games+" qualified");
        $("qualification-progress").max=row.total;$("qualification-progress").value=row.completed;
        $("qualification-advance").disabled=!!active||row.state!=="created";
        $("qualification-holdout").disabled=!!active||row.state!=="ready";
        $("qualification-result").textContent=JSON.stringify(row.games,null,2);
    }
    $("active-detail").hidden=!activeRun||!activeRuns.available;
    activeJob=null;$("active-cancel").disabled=true;
    if(activeRun&&activeRuns.available){
        const row=await api("active-learning/"+activeRun);
        const job=active?await api("jobs/"+active):null;
        if(generation!==trainingGeneration)return;
        if(job?.kind==="active-training"&&job.progress?.active_run===activeRun&&job.state==="running")activeJob=job.id;
        const p=job?.progress?.active_run===activeRun?job.progress:null;
        $("active-state").textContent=row.state+" · "+row.completed+" / "+row.total+
            (p?.game?" · "+p.game+" · stage "+p.stage+" · episode "+p.episode+"/"+p.total_episodes:"")+
            (row.error?" · "+row.error:"");
        $("active-progress").max=row.total;$("active-progress").value=row.completed;
        $("active-advance").disabled=!!active||row.state!=="created";
        $("active-recover").disabled=!!active||!["running-training","failed-training"].includes(row.state);
        $("active-holdout").disabled=!!active||row.state!=="ready";
        $("active-cancel").disabled=!activeJob||!!job?.cancel_requested;
        const curves=$("active-curves");curves.replaceChildren();
        for(const [game,stages] of Object.entries(row.games)){
            for(const stage of stages){
                const summary=row.holdout?.games?.[game]?.find(s=>s.stage===stage.stage)?.holdout||stage.development;
                const line=document.createElement("div");line.className="evidence-row";
                const head=document.createElement("strong");head.textContent=game+" · stage "+stage.stage+" · "+(row.holdout_evaluated?"holdout":"development");
                const detail=document.createElement("small");
                detail.textContent=["guided","uniform","initial","random"].map(a=>a+": "+summary[a].mean_reward+" return, "+summary[a].positive_terminals+"/"+summary[a].episodes+" positive terminals").join(" · ");
                const cost=document.createElement("small");
                cost.textContent="Guided/uniform collection actions "+stage.metrics.guided.collection.actions+"/"+stage.metrics.uniform.collection.actions+" · "+stage.metrics.guided.optimizer_steps+" optimizer steps per arm";
                line.append(head,detail,cost);curves.append(line);
            }
        }
        $("active-result").textContent=JSON.stringify(row,null,2);
    }
    $("research-create").disabled=!researchRuns.available||!!active;
    $("research-detail").hidden=!researchRun||!researchRuns.available;
    researchJob=null;researchReport=null;$("research-cancel").disabled=true;
    if(researchRun&&researchRuns.available){
        const row=await api("research/"+researchRun);
        const job=active?await api("jobs/"+active):null;
        if(generation!==trainingGeneration)return;
        researchReport=row;
        const p=job?.progress?.research_run===researchRun?job.progress:null;
        if(job?.kind==="research-training"&&p&&job.state==="running")researchJob=job.id;
        $("research-state").textContent=row.state+" · "+row.completed+" / "+row.total+
            (p?.episode?" · repetition "+p.repetition+" · episode "+p.episode+"/"+p.total_episodes:"");
        $("research-progress").max=row.total;$("research-progress").value=row.completed;
        for(const id of ["research-advance","research-all"])$(id).disabled=!!active||row.state!=="created";
        $("research-recover").disabled=!!active||!["running-training","failed-training"].includes(row.state);
        $("research-holdout").disabled=!!active||row.state!=="ready";
        $("research-cancel").disabled=!researchJob||!!job?.cancel_requested;
        drawResearchChart(row);
        const curves=$("research-curves");curves.replaceChildren();
        for(const r of row.repetitions){
            for(const stage of r.stages){
                const summary=stage.holdout||stage.development;
                const line=document.createElement("div");line.className="evidence-row";
                const head=document.createElement("strong");head.textContent="Seed "+r.seed+" · "+stage.episode+" episodes · "+(stage.holdout?"holdout":"development");
                const detail=document.createElement("small");detail.textContent=["candidate","plain","initial","random"].map(a=>a+": "+summary[a].mean_reward+" return, "+summary[a].positive_terminals+"/"+summary[a].episodes+" positive terminals").join(" · ");
                const cost=document.createElement("small");cost.textContent=stage.optimizer_steps+" updates per arm · "+stage.collected_actions+" collected actions · "+stage.replay_transitions+" retained transitions";
                line.append(head,detail,cost);curves.append(line);
            }
        }
        $("research-result").textContent=JSON.stringify(row.aggregate||{spec:row.spec},null,2);
        const comparison=$("research-compare"),previous=comparison.value;
        comparison.replaceChildren(new Option("None",""));
        for(const other of researchRuns.runs.filter(r=>r.id!==researchRun&&r.state==="complete")){
            comparison.append(new Option(other.game+" · "+other.algorithm+" · "+other.id.slice(0,8),other.id));
        }
        if([...comparison.options].some(o=>o.value===previous))comparison.value=previous;
        comparison.disabled=row.state!=="complete";
        await compareResearch(generation);
        if(generation!==trainingGeneration)return;
    }
    const referenceList=$("reference-runs");referenceList.replaceChildren();
    $("reference-availability").textContent=referenceRuns.available?"Optional CPU neural runtime detected.":"Install cv-play[neural] to enable extended reference evaluation.";
    if(!referenceRuns.runs.length)referenceList.textContent="No reference runs yet.";
    for(const row of referenceRuns.runs){
        const button=jobButton((row.games||[]).join(", ")||"Reference",row.state,async()=>{referenceRun=row.id;await refreshTraining();});
        button.disabled=row.state==="unavailable";referenceList.append(button);
    }
    if(!referenceRuns.runs.some(row=>row.id===referenceRun&&row.state!=="unavailable"))referenceRun=null;
    $("reference-create").disabled=!referenceRuns.available||!!active;
    $("reference-detail").hidden=!referenceRun||!referenceRuns.available;
    if(referenceRun&&referenceRuns.available){
        const row=await api("reference-validation/"+referenceRun);
        if(generation!==trainingGeneration)return;
        $("reference-state").textContent=row.state+(row.error?" · "+row.error:"")+
            (!active&&row.state.startsWith("running-")?" · interrupted; create a new run":"");
        $("reference-advance").disabled=!!active||row.state!=="created";
        $("reference-holdout").disabled=!!active||row.state!=="ready";
        $("reference-export").disabled=!row.report;
        const results=$("reference-results");results.replaceChildren();
        for(const [game,report] of Object.entries(row.report?.games||{})){
            const line=document.createElement("div");line.className="evidence-row";
            const head=document.createElement("strong");head.textContent=game+" · "+(report.selected?.algorithm||"No complete candidate");
            const cost=document.createElement("small");cost.textContent=(report.cost?.training_actions??0)+" training actions · "+(report.cost?.optimizer_steps??0)+" optimizer steps";
            line.append(head,cost);
            const observations=report.holdout||report.development;
            if(observations?.length){const detail=document.createElement("small");detail.textContent=(report.holdout?"Holdout: ":"Development: ")+observations.map(r=>"candidate "+r.candidate.mean_reward+" / random "+r.random.mean_reward).join(" · ")+(report.holdout?" · "+(report.qualified?"qualified":"not qualified"):"");line.append(detail);}
            if(report.holdout&&!report.holdout.length){const detail=document.createElement("small");detail.textContent="No complete selected holdout candidate";line.append(detail);}
            results.append(line);
        }
        $("reference-result").textContent=JSON.stringify(row.report||{spec:row.spec},null,2);
    }
    const transferList=$("transfer-runs");transferList.replaceChildren();
    $("transfer-availability").textContent=transferRuns.available?"Optional CPU neural runtime detected.":"Install cv-play[neural] to enable transfer validation.";
    if(!transferRuns.runs.length)transferList.textContent="No transfer runs yet.";
    for(const row of transferRuns.runs){
        const button=jobButton((row.games||[]).join(", ")||"Transfer",row.state,async()=>{transferRun=row.id;await refreshTraining();});
        button.disabled=row.state==="unavailable";transferList.append(button);
    }
    if(!transferRuns.runs.some(row=>row.id===transferRun&&row.state!=="unavailable"))transferRun=null;
    $("transfer-create").disabled=!transferRuns.available||!!active;
    $("transfer-detail").hidden=!transferRun||!transferRuns.available;
    if(transferRun&&transferRuns.available){
        const row=await api("transfer-validation/"+transferRun);
        if(generation!==trainingGeneration)return;
        $("transfer-state").textContent=row.state+(row.error?" · "+row.error:"")+
            (!active&&row.state.startsWith("running-")?" · interrupted; create a new run":"");
        $("transfer-advance").disabled=!!active||row.state!=="created";
        $("transfer-holdout").disabled=!!active||row.state!=="ready";
        $("transfer-export").disabled=!row.report;
        const results=$("transfer-results");results.replaceChildren();
        for(const rep of row.report?.repetitions||[]){
            const line=document.createElement("div");line.className="evidence-row";
            const head=document.createElement("strong");head.textContent=rep.game+" · repetition "+(rep.repetition+1)+" · seed "+rep.seed;
            const cost=document.createElement("small");cost.textContent=rep.replay_transitions+" target transitions · "+rep.source_cost.source_training_transitions+" source training transitions · "+rep.source_cost.source_optimizer_steps+" source updates";
            line.append(head,cost);
            for(const stage of rep.stages){
                const variants=stage.variants||{development:{summary:stage.development}};
                for(const [variant,report] of Object.entries(variants)){
                    const detail=document.createElement("small");
                    detail.textContent=stage.updates+" target updates · "+variant+": "+Object.entries(report.summary).map(([arm,m])=>arm+" "+m.mean_reward.toFixed(2)+" ("+m.positive_terminals+"/"+m.episodes+" positive terminals)").join(" · ");
                    line.append(detail);
                }
            }
            results.append(line);
        }
        $("transfer-result").textContent=JSON.stringify(row.report||{spec:row.spec},null,2);
    }
    const validationList=$("learning-validation-runs");validationList.replaceChildren();
    $("learning-validation-availability").textContent=learningValidationRuns.available?"Optional CPU neural runtime detected.":"Install cv-play[neural] to enable learning validation.";
    if(!learningValidationRuns.runs.length)validationList.textContent="No learning validation runs yet.";
    for(const row of learningValidationRuns.runs){
        const button=jobButton((row.games||[]).join(", ")||"Learning validation",row.state,async()=>{learningValidationRun=row.id;await refreshTraining();});
        button.disabled=row.state==="unavailable";validationList.append(button);
    }
    if(!learningValidationRuns.runs.some(row=>row.id===learningValidationRun&&row.state!=="unavailable"))learningValidationRun=null;
    $("learning-validation-create").disabled=!learningValidationRuns.available||!!active;
    $("learning-validation-detail").hidden=!learningValidationRun||!learningValidationRuns.available;
    if(learningValidationRun&&learningValidationRuns.available){
        const row=await api("learning-validation/"+learningValidationRun);
        if(generation!==trainingGeneration)return;
        $("learning-validation-state").textContent=row.state+(row.error?" · "+row.error:"")+
            (!active&&row.state.startsWith("running-")?" · interrupted; create a new run":"");
        $("learning-validation-advance").disabled=!!active||row.state!=="created";
        $("learning-validation-holdout").disabled=!!active||row.state!=="ready";
        $("learning-validation-export").disabled=!row.report;
        const results=$("learning-validation-results");results.replaceChildren();
        const aggregate=$("learning-validation-aggregate");aggregate.replaceChildren();
        if(row.report?.cost){
            const cost=document.createElement("small");
            cost.textContent=row.report.cost.total_actions+" native actions · "+row.report.cost.optimizer_steps+" optimizer steps"+(row.report.cost.reconstruction_included?" · reconstruction included":" · training phase only");
            results.append(cost);
        }
        for(const rep of row.report?.repetitions||[]){
            const line=document.createElement("div");line.className="evidence-row";
            const head=document.createElement("strong");head.textContent=rep.game+" · repetition "+(rep.repetition+1)+" · seed "+rep.seed;line.append(head);
            for(const stage of rep.stages){
                const detail=document.createElement("small");
                const phase=stage.holdout?"holdout":"development";
                detail.textContent=stage.episodes+" training episodes · "+phase+": "+Object.entries(stage.holdout||stage.development).map(([arm,m])=>arm+" "+m.mean_reward.toFixed(2)+" ("+m.positive_terminals+"/"+m.episodes+" positive)").join(" · ");line.append(detail);
                const cost=document.createElement("small");
                cost.textContent=Object.entries(stage.metrics).map(([arm,m])=>arm+": "+m.collection.actions+" collected actions, "+m.positive_training_terminals+" training positives, "+m.optimizer_steps+" updates").join(" · ");line.append(cost);
            }
            results.append(line);
        }
        for(const [game,stages] of Object.entries(row.report?.aggregate||{})){
            const line=document.createElement("div");line.className="evidence-row";
            const head=document.createElement("strong");head.textContent=game+" · across repetitions";line.append(head);
            for(const stage of stages){
                const detail=document.createElement("small");
                detail.textContent=stage.episodes+" training episodes: "+Object.entries(stage.arms).map(([arm,m])=>arm+" "+m.mean_of_repetition_means.toFixed(2)+" ["+m.min_mean.toFixed(2)+", "+m.max_mean.toFixed(2)+"] ("+m.positive_terminals+"/"+m.episodes+" positive)").join(" · ");line.append(detail);
            }
            aggregate.append(line);
        }
        $("learning-validation-result").textContent=JSON.stringify(row.report||{spec:row.spec},null,2);
    }
    const conversionList=$("conversion-validation-runs");conversionList.replaceChildren();
    $("conversion-validation-availability").textContent=conversionValidationRuns.available?"Optional CPU neural runtime detected.":"Install cv-play[neural] to enable success conversion.";
    if(!conversionValidationRuns.runs.length)conversionList.textContent="No success conversion runs yet.";
    for(const row of conversionValidationRuns.runs){
        const button=jobButton((row.games||[]).join(", ")||"Success conversion",row.state,async()=>{conversionValidationRun=row.id;await refreshTraining();});
        button.disabled=row.state==="unavailable";conversionList.append(button);
    }
    if(!conversionValidationRuns.runs.some(row=>row.id===conversionValidationRun&&row.state!=="unavailable"))conversionValidationRun=null;
    $("conversion-validation-create").disabled=!conversionValidationRuns.available||!!active;
    $("conversion-validation-detail").hidden=!conversionValidationRun||!conversionValidationRuns.available;
    if(conversionValidationRun&&conversionValidationRuns.available){
        const row=await api("conversion-validation/"+conversionValidationRun);
        if(generation!==trainingGeneration)return;
        $("conversion-validation-state").textContent=row.state+(row.error?" · "+row.error:"")+
            (!active&&row.state.startsWith("running-")?" · interrupted; create a new run":"");
        $("conversion-validation-advance").disabled=!!active||row.state!=="created";
        $("conversion-validation-holdout").disabled=!!active||row.state!=="ready";
        $("conversion-validation-export").disabled=!row.report;
        const results=$("conversion-validation-results");results.replaceChildren();
        const aggregate=$("conversion-validation-aggregate");aggregate.replaceChildren();
        if(row.report?.cost){
            const cost=document.createElement("small");
            cost.textContent=row.report.cost.total_actions+" native actions · "+row.report.cost.optimizer_steps+" optimizer steps · "+row.report.cost.auxiliary_samples+" auxiliary samples"+(row.report.cost.reconstruction_included?" · reconstruction included":" · training phase only");
            results.append(cost);
        }
        for(const rep of row.report?.repetitions||[]){
            const line=document.createElement("div");line.className="evidence-row";
            const head=document.createElement("strong");head.textContent=rep.game+" · repetition "+(rep.repetition+1)+" · seed "+rep.seed;line.append(head);
            const evidence=document.createElement("small");evidence.textContent=rep.corpus.distinct_positive_trajectories+" distinct successful trajectories · "+rep.corpus.positive_labels+" positive labels / "+rep.corpus.distinct_transitions+" distinct transitions";line.append(evidence);
            for(const stage of rep.stages){
                const detail=document.createElement("small");
                const phase=stage.holdout?"holdout":"development";
                detail.textContent=stage.updates+" requested updates · "+phase+": "+Object.entries(stage.holdout||stage.development).map(([arm,m])=>arm+" "+m.mean_reward.toFixed(2)+" ("+m.positive_terminals+"/"+m.episodes+" positive)").join(" · ");line.append(detail);
                const cost=document.createElement("small");
                cost.textContent=Object.entries(stage.metrics).map(([arm,m])=>arm+": "+m.updates+" actual updates, "+m.sampled+" primary samples"+(m.aux_sampled!==undefined?", "+m.aux_sampled+" auxiliary samples":"")+(m.skipped_no_success?" (no success evidence)":"")).join(" · ");line.append(cost);
            }
            results.append(line);
        }
        for(const [game,stages] of Object.entries(row.report?.aggregate||{})){
            const line=document.createElement("div");line.className="evidence-row";
            const head=document.createElement("strong");head.textContent=game+" · across repetitions";line.append(head);
            for(const stage of stages){
                const detail=document.createElement("small");
                detail.textContent=stage.updates+" requested updates: "+Object.entries(stage.arms).map(([arm,m])=>arm+" "+m.mean_of_repetition_means.toFixed(2)+" ["+m.min_mean.toFixed(2)+", "+m.max_mean.toFixed(2)+"] ("+m.positive_terminals+"/"+m.episodes+" positive)"+(m.trained_repetitions!==undefined?", "+m.trained_repetitions+" trained reps":"")+(m.auxiliary_repetitions!==undefined?", "+m.auxiliary_repetitions+" with auxiliary labels":"")).join(" · ");line.append(detail);
            }
            aggregate.append(line);
        }
        $("conversion-validation-result").textContent=JSON.stringify(row.report||{spec:row.spec},null,2);
    }
    if(active)trainingTimer=setTimeout(guard(refreshTraining),750);
}
$("refresh-training").addEventListener("click",guard(async()=>{await loadProfiles();await refreshTraining();}));
$("training-profile").addEventListener("change",guard(async()=>{trainingJob=null;await refreshTraining();}));
$("training-form").addEventListener("submit",guard(async()=>{
    const profile=$("training-profile").value;
    const row=await api("profiles/"+profile+"/training",{explorer:$("explorer").value,iterations:Number($("iterations").value),episodes:Number($("episodes").value),max_steps:Number($("steps").value),autonomous:$("autonomous").checked});
    trainingJob={profile,id:row.id};await refreshTraining();
}));
for(const action of ["start","pause","cancel"])$("training-"+action).addEventListener("click",guard(async()=>{
    if(!trainingJob)return;
    await api("profiles/"+trainingJob.profile+"/training/"+trainingJob.id+"/"+action,{});
    await refreshTraining();
}));
$("algorithm").addEventListener("change",()=>{
    const relative=$("algorithm").value==="relative";
    $("learning-episodes").min=$("algorithm").value==="actor-critic"?16:8;
    $("learning-episodes").value=$("learning-episodes").min;
    $("learning-episodes").disabled=relative;$("learning-seed").disabled=relative;
    if(relative)$("learning-seed").value="0";
});
$("learning-form").addEventListener("submit",guard(async()=>{
    const row=await api("learning",{algorithm:$("algorithm").value,episodes:Number($("learning-episodes").value),seed:Number($("learning-seed").value),device:"cpu"});
    learningRun=row.id;await refreshTraining();
}));
$("learning-advance").addEventListener("click",guard(async()=>{if(learningRun){await api("learning/"+learningRun+"/advance",{holdout:false});await refreshTraining();}}));
$("learning-holdout").addEventListener("click",guard(async()=>{if(learningRun&&confirm("Evaluate only this frozen candidate on the public holdout?")){await api("learning/"+learningRun+"/advance",{holdout:true});await refreshTraining();}}));
$("qualification-form").addEventListener("submit",guard(async()=>{
    const row=await api("qualification",{games:["board","platformer","management","racing","rpg","strategy"],episodes:Number($("qualification-episodes").value),steps:Number($("qualification-steps").value),repetitions:Number($("qualification-repetitions").value),neural:$("qualification-neural").checked});
    qualificationRun=row.id;await refreshTraining();
}));
$("qualification-advance").addEventListener("click",guard(async()=>{if(qualificationRun){await api("qualification/"+qualificationRun+"/advance",{holdout:false});await refreshTraining();}}));
$("qualification-holdout").addEventListener("click",guard(async()=>{if(qualificationRun&&confirm("Reproduce development evidence and evaluate frozen policies on public holdout?")){await api("qualification/"+qualificationRun+"/advance",{holdout:true});await refreshTraining();}}));
$("active-form").addEventListener("submit",guard(async()=>{
    const games=Array.from(document.querySelectorAll('input[name="active-game"]:checked'),el=>el.value);
    const raw=$("active-horizons").value.trim();
    if(!/^\d+(\s*,\s*\d+){1,2}$/.test(raw))throw new Error("Enter two or three comma-separated horizons.");
    const row=await api("active-learning",{games,horizons:raw.split(",").map(Number),episodes:Number($("active-episodes").value),updates:Number($("active-updates").value),seed:Number($("active-seed").value)});
    activeRun=row.id;await refreshTraining();
}));
$("active-advance").addEventListener("click",guard(async()=>{if(activeRun){await api("active-learning/"+activeRun+"/advance",{holdout:false});await refreshTraining();}}));
$("active-holdout").addEventListener("click",guard(async()=>{if(activeRun&&confirm("Reproduce every completed game and evaluate all frozen stages on public holdout?")){await api("active-learning/"+activeRun+"/advance",{holdout:true});await refreshTraining();}}));
$("active-recover").addEventListener("click",guard(async()=>{if(activeRun&&confirm("Discard the incomplete game claim and recover the last completed boundary?")){await api("active-learning/"+activeRun+"/recover",{});await refreshTraining();}}));
$("active-cancel").addEventListener("click",guard(async()=>{if(activeJob){await api("jobs/"+activeJob+"/cancel",{});await refreshTraining();}}));
function drawResearchChart(row){
    const container=$("research-chart");container.replaceChildren();
    if(!row.repetitions.length)return;
    const points=row.spec.checkpoints.map((episode,i)=>{
        const stages=row.repetitions.map(r=>r.stages[i]).filter(Boolean);
        if(!stages.length)return null;
        const mean=a=>stages.reduce((sum,s)=>sum+(row.holdout_evaluated?s.holdout:s.development)[a].mean_reward,0)/stages.length;
        return {episode,candidate:mean("candidate"),plain:mean("plain")};
    }).filter(Boolean);
    if(!points.length||points.some(p=>!Number.isFinite(p.candidate)||!Number.isFinite(p.plain)))return;
    const values=points.flatMap(p=>[p.candidate,p.plain]);
    const low=Math.min(0,...values),high=Math.max(0,...values);
    const range=high-low||1;
    const ns="http://www.w3.org/2000/svg";
    function el(name,attrs={},text){
        const node=document.createElementNS(ns,name);
        for(const [key,value] of Object.entries(attrs))node.setAttribute(key,String(value));
        if(text!==undefined)node.textContent=text;
        return node;
    }
    const svg=el("svg",{viewBox:"0 0 480 156",width:"100%",role:"img","aria-label":"Mean native return by training checkpoint"});
    svg.append(el("title",{},"Mean native return across completed repetitions"));
    const x=i=>points.length===1?260:48+i*400/(points.length-1);
    const y=v=>14+(high-v)*104/range;
    svg.append(el("line",{x1:48,x2:448,y1:y(0),y2:y(0),stroke:"currentColor","stroke-opacity":".3"}));
    svg.append(el("text",{x:42,y:17,"text-anchor":"end","font-size":10,fill:"currentColor"},high.toPrecision(3)));
    svg.append(el("text",{x:42,y:121,"text-anchor":"end","font-size":10,fill:"currentColor"},low.toPrecision(3)));
    for(const [arm,dash] of [["candidate",false],["plain",true]]){
        const color=dash?"var(--muted)":"var(--accent)";
        const line=el("polyline",{points:points.map((p,i)=>x(i)+","+y(p[arm])).join(" "),fill:"none",stroke:color,"stroke-width":2.5});
        if(dash)line.setAttribute("stroke-dasharray","5 4");
        svg.append(line);
        points.forEach((p,i)=>svg.append(el("circle",{cx:x(i),cy:y(p[arm]),r:3,fill:color})));
    }
    points.forEach((p,i)=>svg.append(el("text",{x:x(i),y:139,"text-anchor":"middle","font-size":11,fill:"currentColor"},String(p.episode))));
    const caption=document.createElement("p");caption.className="muted";
    caption.textContent=(row.holdout_evaluated?"Holdout":"Development")+" mean native return · candidate (solid), plain DQN (dashed) · episode checkpoints";
    container.append(svg,caption);
}
function researchBody(holdout,all){
    const field=$("research-memory"),value=field.value;
    if(!field.checkValidity())throw Error("Enter a memory estimate between 1024 and 65536 MiB.");
    return {holdout,all,memory_mib:value===""?null:Number(value)};
}
$("research-form").addEventListener("submit",guard(async()=>{
    const raw=$("research-checkpoints").value.trim();
    if(!/^\d+(\s*,\s*\d+){0,3}$/.test(raw))throw Error("Enter one to four comma-separated checkpoints.");
    const row=await api("research",{game:$("research-game").value,algorithm:$("research-algorithm").value,checkpoints:raw.split(",").map(Number),steps:Number($("research-steps").value),updates:Number($("research-updates").value),repetitions:Number($("research-repetitions").value),evaluation_episodes:Number($("research-evaluation").value),seed:Number($("research-seed").value)});
    researchRun=row.id;await refreshTraining();
}));
for(const [id,all] of [["research-advance",false],["research-all",true]])$(id).addEventListener("click",guard(async()=>{
    if(researchRun){await api("research/"+researchRun+"/advance",researchBody(false,all));await refreshTraining();}
}));
$("research-holdout").addEventListener("click",guard(async()=>{
    if(researchRun&&confirm("Reconstruct all training and authorize frozen public holdout?")){await api("research/"+researchRun+"/advance",researchBody(true,false));await refreshTraining();}
}));
$("research-recover").addEventListener("click",guard(async()=>{
    if(researchRun&&confirm("Discard the incomplete repetition claim?")){await api("research/"+researchRun+"/recover",{});await refreshTraining();}
}));
$("research-cancel").addEventListener("click",guard(async()=>{if(researchJob){await api("jobs/"+researchJob+"/cancel",{});await refreshTraining();}}));
$("research-export").addEventListener("click",guard(async()=>{
    if(!researchRun)return;
    const selected=researchRun;
    const row=await api("research/"+selected);
    if(researchRun!==selected||row.id!==selected)return;
    const url=URL.createObjectURL(new Blob([JSON.stringify(row,null,2)],{type:"application/json"}));
    const a=document.createElement("a");a.href=url;a.download="cv-play-research-"+row.id+".json";a.click();
    setTimeout(()=>URL.revokeObjectURL(url),1000);
}));
async function compareResearch(generation=trainingGeneration){
    const otherId=$("research-compare").value,selected=researchReport,container=$("research-comparison");
    container.replaceChildren();
    if(!otherId||selected?.state!=="complete")return;
    const other=await api("research/"+otherId);
    if(generation!==trainingGeneration||researchReport!==selected||$("research-compare").value!==otherId)return;
    const fields=["game","checkpoints","steps","updates","repetitions","evaluation_episodes","seed","runtime"];
    if(other.state!=="complete"||fields.some(k=>JSON.stringify(other.spec[k])!==JSON.stringify(selected.spec[k]))){
        container.textContent="Runs use different scopes or budgets; direct comparison disabled.";return;
    }
    for(const a of selected.aggregate){
        const b=other.aggregate.find(s=>s.episode===a.episode);
        if(!b)continue;
        const line=document.createElement("div");line.className="evidence-row";
        line.textContent=a.episode+" episodes · "+selected.spec.algorithm+" vs plain Δ "+a.mean_delta+
            " · "+other.spec.algorithm+" vs plain Δ "+b.mean_delta;
        container.append(line);
    }
}
$("research-compare").addEventListener("change",guard(async()=>compareResearch()));
$("reference-form").addEventListener("submit",guard(async()=>{
    const games=Array.from(document.querySelectorAll('input[name="reference-game"]:checked'),el=>el.value);
    const row=await api("reference-validation",{games,episodes:Number($("reference-episodes").value),steps:Number($("reference-steps").value),repetitions:Number($("reference-repetitions").value),evaluation_episodes:Number($("reference-evaluation").value)});
    referenceRun=row.id;await refreshTraining();
}));
$("reference-advance").addEventListener("click",guard(async()=>{if(referenceRun){await api("reference-validation/"+referenceRun+"/advance",{holdout:false});await refreshTraining();}}));
$("reference-holdout").addEventListener("click",guard(async()=>{if(referenceRun&&confirm("Reconstruct all candidates and authorize frozen public holdout?")){await api("reference-validation/"+referenceRun+"/advance",{holdout:true});await refreshTraining();}}));
$("reference-export").addEventListener("click",guard(async()=>{
    if(!referenceRun)return;
    const selected=referenceRun,row=await api("reference-validation/"+selected);
    if(referenceRun!==selected||row.id!==selected||!row.report)return;
    const url=URL.createObjectURL(new Blob([JSON.stringify(row,null,2)],{type:"application/json"}));
    const a=document.createElement("a");a.href=url;a.download="cv-play-reference-"+row.id+".json";a.click();
    setTimeout(()=>URL.revokeObjectURL(url),1000);
}));
$("transfer-form").addEventListener("submit",guard(async()=>{
    const games=Array.from(document.querySelectorAll('input[name="transfer-game"]:checked'),el=>el.value);
    const row=await api("transfer-validation",{games,episodes:Number($("transfer-episodes").value),steps:Number($("transfer-steps").value),updates:Number($("transfer-updates").value),repetitions:Number($("transfer-repetitions").value)});
    transferRun=row.id;await refreshTraining();
}));
$("transfer-advance").addEventListener("click",guard(async()=>{if(transferRun){await api("transfer-validation/"+transferRun+"/advance",{holdout:false});await refreshTraining();}}));
$("transfer-holdout").addEventListener("click",guard(async()=>{if(transferRun&&confirm("Reconstruct all source and target repetitions and authorize frozen public holdout?")){await api("transfer-validation/"+transferRun+"/advance",{holdout:true});await refreshTraining();}}));
$("transfer-export").addEventListener("click",guard(async()=>{
    if(!transferRun)return;
    const selected=transferRun,row=await api("transfer-validation/"+selected);
    if(transferRun!==selected||row.id!==selected||!row.report)return;
    const url=URL.createObjectURL(new Blob([JSON.stringify(row,null,2)],{type:"application/json"}));
    const a=document.createElement("a");a.href=url;a.download="cv-play-transfer-"+row.id+".json";a.click();
    setTimeout(()=>URL.revokeObjectURL(url),1000);
}));
$("learning-validation-form").addEventListener("submit",guard(async()=>{
    const games=Array.from(document.querySelectorAll('input[name="learning-validation-game"]:checked'),el=>el.value);
    const row=await api("learning-validation",{games,episodes:Number($("learning-validation-episodes").value),steps:Number($("learning-validation-steps").value),updates:Number($("learning-validation-updates").value),repetitions:Number($("learning-validation-repetitions").value)});
    learningValidationRun=row.id;await refreshTraining();
}));
$("learning-validation-advance").addEventListener("click",guard(async()=>{if(learningValidationRun){await api("learning-validation/"+learningValidationRun+"/advance",{holdout:false});await refreshTraining();}}));
$("learning-validation-holdout").addEventListener("click",guard(async()=>{if(learningValidationRun&&confirm("Reconstruct all repetitions and authorize frozen public holdout?")){await api("learning-validation/"+learningValidationRun+"/advance",{holdout:true});await refreshTraining();}}));
$("learning-validation-export").addEventListener("click",guard(async()=>{
    if(!learningValidationRun)return;
    const selected=learningValidationRun,row=await api("learning-validation/"+selected);
    if(learningValidationRun!==selected||row.id!==selected||!row.report)return;
    const url=URL.createObjectURL(new Blob([JSON.stringify(row,null,2)],{type:"application/json"}));
    const a=document.createElement("a");a.href=url;a.download="cv-play-learning-validation-"+row.id+".json";a.click();
    setTimeout(()=>URL.revokeObjectURL(url),1000);
}));
$("conversion-validation-form").addEventListener("submit",guard(async()=>{
    const games=Array.from(document.querySelectorAll('input[name="conversion-validation-game"]:checked'),el=>el.value);
    const row=await api("conversion-validation",{games,episodes:Number($("conversion-validation-episodes").value),steps:Number($("conversion-validation-steps").value),updates:Number($("conversion-validation-updates").value),repetitions:Number($("conversion-validation-repetitions").value)});
    conversionValidationRun=row.id;await refreshTraining();
}));
$("conversion-validation-advance").addEventListener("click",guard(async()=>{if(conversionValidationRun){await api("conversion-validation/"+conversionValidationRun+"/advance",{holdout:false});await refreshTraining();}}));
$("conversion-validation-holdout").addEventListener("click",guard(async()=>{if(conversionValidationRun&&confirm("Reconstruct all repetitions and authorize frozen public holdout?")){await api("conversion-validation/"+conversionValidationRun+"/advance",{holdout:true});await refreshTraining();}}));
$("conversion-validation-export").addEventListener("click",guard(async()=>{
    if(!conversionValidationRun)return;
    const selected=conversionValidationRun,row=await api("conversion-validation/"+selected);
    if(conversionValidationRun!==selected||row.id!==selected||!row.report)return;
    const url=URL.createObjectURL(new Blob([JSON.stringify(row,null,2)],{type:"application/json"}));
    const a=document.createElement("a");a.href=url;a.download="cv-play-conversion-validation-"+row.id+".json";a.click();
    setTimeout(()=>URL.revokeObjectURL(url),1000);
}));
$("algorithm").dispatchEvent(new Event("change"));

let liveJob=null,liveWindows=[],liveTimer=null,liveSequence=0,liveUrl=null,liveBackends={},liveGeneration=0,liveStarting=false,liveSetupProfile=null;
let liveDiscovery=null,liveDiscoveryInspectGeneration=0;
function resetLiveDiscovery(){
    liveDiscovery=null;++liveDiscoveryInspectGeneration;
    $("live-discovery-policy").value="off";$("live-discovery-id").value="";
    $("live-discovery-saved").replaceChildren(new Option("Choose a checkpoint",""));
    $("live-discovery-status").textContent="";
}
function liveDiscoveryChanged(){
    const enabled=$("live-mode").value==="explore"&&nativeGame(managedProfiles.find(p=>p.id===$("live-profile").value)?.game);
    const busy=!!liveJob||liveStarting,policy=$("live-discovery-policy").value;
    $("live-discovery-options").hidden=!enabled;
    $("live-discovery-policy").disabled=!enabled||busy;
    $("live-discovery-new").hidden=!enabled||policy!=="new";
    $("live-discovery-resume").hidden=!enabled||policy!=="resume";
    $("live-discovery-slices").disabled=!enabled||busy||policy!=="new";
    $("live-discovery-id").disabled=!enabled||busy||policy!=="resume";
    $("live-discovery-inspect").disabled=!enabled||busy||policy!=="resume";
    $("live-discovery-list").disabled=!enabled||busy||policy!=="resume";
    $("live-discovery-saved").disabled=!enabled||busy||policy!=="resume";
}
function showLiveDiscovery(snapshot){
    $("live-discovery-status").textContent="Checkpoint "+snapshot.job+" · "+snapshot.status+
        " · "+snapshot.used.actions+"/"+snapshot.limits.actions+" reserved actions · "+
        snapshot.evidence.length+" completed recordings · at least "+
        snapshot.progress.screens_discovered+" observed states / "+
        snapshot.progress.controls_discovered+" controls (not verified)";
}
$("live-discovery-policy").addEventListener("change",()=>{++liveDiscoveryInspectGeneration;liveDiscoveryChanged();});
$("live-discovery-id").addEventListener("input",()=>{
    liveDiscovery=null;++liveDiscoveryInspectGeneration;$("live-discovery-status").textContent="";
});
$("live-discovery-saved").addEventListener("change",()=>{
    if(!$("live-discovery-saved").value)return;
    $("live-discovery-id").value=$("live-discovery-saved").value;
    liveDiscovery=null;++liveDiscoveryInspectGeneration;
    $("live-discovery-status").textContent="Inspect this checkpoint before starting.";
});
$("live-discovery-list").addEventListener("click",guard(async()=>{
    const profile=$("live-profile").value,generation=++liveDiscoveryInspectGeneration;
    if(!profile||liveJob||liveStarting)return;
    const result=await api("profiles/"+profile+"/discovery-checkpoints");
    if(generation!==liveDiscoveryInspectGeneration||profile!==$("live-profile").value||
            $("live-mode").value!=="explore"||liveJob||liveStarting)return;
    const select=$("live-discovery-saved");
    select.replaceChildren(new Option("Choose a checkpoint",""));
    for(const entry of result.checkpoints.filter(row=>row.mode==="train")){
        select.append(new Option(entry.status+" · "+entry.recordings+" recordings · "+entry.job,entry.job));
    }
    $("live-discovery-status").textContent=(select.options.length-1)+" saved exploration checkpoints"+
        (result.invalid?" · "+result.invalid+" unreadable":"")+". Choose one and inspect it.";
}));
$("live-discovery-inspect").addEventListener("click",guard(async()=>{
    const profile=$("live-profile").value,id=$("live-discovery-id").value.trim();
    if(liveJob||liveStarting||!/^[a-f0-9]{32}$/.test(id))throw Error("Enter a 32-character checkpoint ID.");
    const generation=++liveDiscoveryInspectGeneration;
    liveDiscovery=null;
    const result=await api("profiles/"+profile+"/discovery-checkpoints/"+id);
    if(generation!==liveDiscoveryInspectGeneration||profile!==$("live-profile").value||
            id!==$("live-discovery-id").value.trim()||$("live-mode").value!=="explore"||liveJob||liveStarting)return;
    liveDiscovery={...result,profile};
    showLiveDiscovery(liveDiscovery);
}));
function liveProfileChanged(){
    const profile=managedProfiles.find(p=>p.id===$("live-profile").value);
    const native=nativeGame(profile?.game),liveEnabled=!!liveBackends[profile?.game];
    $("window-options").hidden=!native;
    $("native-status").textContent=liveEnabled?"Choose the exact offline game window.":"Selected native backend unavailable. Start cv-play serve --enable-native on a supported local desktop.";
    const linux=profile?.game==="linux-x11";
    $("live-native-check").hidden=!linux;
    $("live-native-check-status").hidden=!linux;
    $("live-native-check").disabled=!linux||!!liveJob||liveStarting;
    $("list-windows").disabled=!liveEnabled||!!liveJob;
    $("live-capabilities").textContent=profile?JSON.stringify(profile.capabilities):"Create a game profile first.";
    $("live-start").disabled=!profile||!!liveJob||liveStarting||(native&&!liveEnabled);
    const unsupported=native&&(!profile.capabilities.keys.length||profile.capabilities.extended.some(k=>k!=="hold")||profile.capabilities.buttons.length||profile.capabilities.keys.includes("f12"));
    const canLearn=!!profile&&!native&&profile.capabilities.extended.some(k=>k==="click"||k==="drag");
    for(const mode of ["learn","evaluate"])$("live-mode").querySelector('option[value="'+mode+'"]').disabled=!canLearn;
    if(!canLearn&&["learn","evaluate"].includes($("live-mode").value))$("live-mode").value="preview";
    $("live-mode").querySelector('option[value="explore"]').disabled=!!unsupported;
    $("live-mode").querySelector('option[value="continuous"]').disabled=!!native;
    if((unsupported&&$("live-mode").value==="explore")||(native&&$("live-mode").value==="continuous"))$("live-mode").value="preview";
    if(liveSetupProfile!==profile?.id){
        liveSetupProfile=profile?.id;$("live-turn-region").value="";liveGeneration++;resetLiveDiscovery();
        $("live-native-check-status").textContent="";
        $("live-learning-variant").value="relative-v1";
        $("live-catalog").value="";$("live-capture-region").value="";$("window").replaceChildren();liveWindows=[];
    }
    liveModeChanged();
    $("live-profile").disabled=!!liveJob||liveStarting;$("live-mode").disabled=!!liveJob||liveStarting;
}
function liveModeChanged(){
    const mode=$("live-mode").value,continuous=mode==="continuous",learning=mode==="learn",evaluating=mode==="evaluate";
    const menu=mode==="model"&&$("live-model-intent").value==="menu";
    const turns=mode==="model"&&$("live-model-intent").value==="turns";
    $("turn-options").hidden=!turns;
    $("live-turn-region").disabled=!turns;
    $("live-model-requests").max=turns?3:16;
    if(turns&&Number($("live-model-requests").value)>3)$("live-model-requests").value=3;
    const regionEnabled=!turns&&["preview","explore","model"].includes(mode)&&nativeGame(managedProfiles.find(p=>p.id===$("live-profile").value)?.game);
    $("capture-region-options").hidden=!regionEnabled;$("live-capture-region").disabled=!regionEnabled;
    $("catalog-options").hidden=(mode!=="play"&&mode!=="model"&&!continuous)||menu||turns;
    $("model-live-options").hidden=mode!=="model";
    $("menu-guard-options").hidden=!menu;$("live-menu-guard").disabled=!menu;
    if(!menu)$("live-menu-guard").value="exact";
    $("live-request-timeout").disabled=mode!=="model";
    $("live-model-requests").disabled=mode!=="model";$("live-model-intent").disabled=mode!=="model";
    const model=managedProfiles.find(p=>p.id===$("live-profile").value)?.model;
    $("live-model-summary").textContent=model?model.model+" · "+model.endpoint+" · thinking: "+model.reasoning_effort:"Save model settings in Game library first.";
    $("continuous-options").hidden=!(continuous||learning);
    $("live-batch-description").textContent=learning?"Registered offline pointer fixtures. Reset after completed terminal or bounded action episode, never after cancellation or uncertainty. Shared duration and action budget.":"Registered offline games only. Reset after a native terminal, never after cancellation or an uncertain stop. All episodes share the same duration and action budget.";
    $("live-episodes").disabled=!(continuous||learning);$("live-actions").disabled=!(continuous||learning);
    $("live-learning-variant-label").hidden=!(learning||evaluating);
    $("live-learning-variant").disabled=!(learning||evaluating)||!!liveJob||liveStarting;
    $("learning-live-options").hidden=!learning;
    const starts={preview:"Start capture-only preview",play:"Start authorized catalog play",explore:"Start authorized exploration",continuous:"Start authorized continuous play",model:"Authorize screenshots and start model play",learn:"Authorize persistent learning and start",evaluate:"Authorize and start frozen evaluation"};
    $("live-start").textContent=starts[mode]||"Start session";
    $("live-start-scope").textContent=mode==="model"?(model?"Starting sends selected game screenshots to "+model.endpoint+" ("+model.model+") and authorizes the profile input scope for this bounded session.":"Save model settings before starting. Model play sends game screenshots to the saved endpoint."):mode==="learn"?"Starting authorizes persistent learning from completed offline reward evidence for this profile.":mode==="evaluate"?"Starting authorizes bounded frozen holdout evaluation; no learner updates or promotion.":mode==="preview"?"Starting permits capture only, without input or model requests.":"Starting authorizes the selected profile input scope and session budget.";
    $("holdout-live-options").hidden=!evaluating;
    $("live-holdout-episodes").disabled=!evaluating;$("live-holdout-steps").disabled=!evaluating;
    $("live-duration-label").hidden=evaluating;$("live-seconds").disabled=evaluating;
    $("exploration-options").hidden=mode!=="explore";
    const nativeExplore=mode==="explore"&&nativeGame(managedProfiles.find(p=>p.id===$("live-profile").value)?.game);
    $("native-exploration-options").hidden=!nativeExplore;
    $("live-stagnation").disabled=!nativeExplore;$("live-settle").disabled=!nativeExplore;
    $("live-remember-controls").disabled=!nativeExplore;$("live-remember-controls").checked=false;
    $("live-inspect-controls").disabled=!nativeExplore||!!liveJob||liveStarting;
    if(!nativeExplore)resetLiveDiscovery();
    liveDiscoveryChanged();
    $("live-control-status").textContent="";
    const durationLimit=continuous||learning?120:(menu||turns)?90:30;
    $("live-seconds").max=durationLimit;
    if(Number($("live-seconds").value)>durationLimit)$("live-seconds").value=durationLimit;
}
function clearPreview(){
    if(liveUrl)URL.revokeObjectURL(liveUrl);
    liveUrl=null;$("live-frame").removeAttribute("src");$("live-frame").hidden=true;$("live-placeholder").hidden=false;
}
async function refreshLive(){
    if(liveStarting)return;
    if($("refresh-live").disabled)return;
    $("refresh-live").disabled=true;$("live-start").disabled=true;
    try{
        const status=await api("status");liveBackends=status.native_backends||{windows:status.native_enabled};
        const policy=status.live_storage_admission;
        $("live-storage-policy").textContent=policy?"Recording admission: "+storageSize(policy.max_session_bytes)+" per possible recording · "+storageSize(policy.min_free_bytes)+" free-space reserve · profile quota "+(policy.profile_recording_quota_bytes===null?"disabled":storageSize(policy.profile_recording_quota_bytes))+" · no automatic deletion.":"";
        await loadProfiles();liveProfileChanged();
        if(liveJob){await pollLive();return;}
        if(status.active_job){
            const row=await api("jobs/"+status.active_job);
            if(["native-preview","native-play","native-explore","native-model","offline-preview","offline-play","offline-explore","offline-continuous","offline-model","offline-learn","offline-evaluate"].includes(row.kind)){
                liveJob=row.id;liveSequence=0;await pollLive();
            }
        }
    }finally{$("refresh-live").disabled=false;if(!liveJob&&!liveStarting){const p=managedProfiles.find(p=>p.id===$("live-profile").value);$("live-start").disabled=!p||(nativeGame(p.game)&&!liveBackends[p.game]);}}
}
$("refresh-live").addEventListener("click",guard(refreshLive));
$("live-profile").addEventListener("change",liveProfileChanged);
$("live-mode").addEventListener("change",liveModeChanged);
$("live-model-intent").addEventListener("change",liveModeChanged);
$("live-native-check").addEventListener("click",guard(async()=>{
    const profile=managedProfiles.find(p=>p.id===$("live-profile").value);
    if(profile?.game!=="linux-x11"||liveJob||liveStarting)return;
    const generation=liveGeneration;
    $("live-native-check").disabled=true;
    try{
        const result=await api("live/readiness/linux-x11");
        if(generation!==liveGeneration||$("live-profile").value!==profile.id||liveJob||liveStarting)return;
        $("live-native-check-status").textContent=result.message;
    }finally{
        if(generation===liveGeneration)$("live-native-check").disabled=!!liveJob||liveStarting;
    }
}));
$("list-windows").addEventListener("click",guard(async()=>{
    const profile=managedProfiles.find(p=>p.id===$("live-profile").value);
    if(!profile||!nativeGame(profile.game)||!liveBackends[profile.game])return;
    const generation=++liveGeneration;
    const rows=await api(profile.game==="windows"?"live/windows":"live/targets/"+profile.game);
    if(generation!==liveGeneration||$("live-profile").value!==profile.id||liveJob||liveStarting)return;
    liveWindows=rows;$("window").replaceChildren();$("live-capture-region").value="";$("live-remember-controls").checked=false;$("live-control-status").textContent="";
    for(const row of liveWindows){const option=document.createElement("option");option.value=row.hwnd||row.xid;option.textContent=row.title+" · "+option.value;$("window").append(option);}
}));
$("window").addEventListener("change",()=>{$("live-capture-region").value="";$("live-control-status").textContent="";$("live-remember-controls").checked=false;});
$("live-capture-region").addEventListener("input",()=>{$("live-remember-controls").checked=false;$("live-control-status").textContent="";});
function readCaptureRegion(input=$("live-capture-region")){
    if(input.disabled||!input.value.trim())return null;
    const parts=input.value.split(",").map(v=>v.trim()),bounds=parts.map(Number);
    if(parts.length!==4||parts.some(v=>!v)||bounds.some(v=>!Number.isFinite(v)||v<0||v>1)||bounds[2]-bounds[0]<.05||bounds[3]-bounds[1]<.05)throw Error("Enter four normalized region coordinates with at least 5% width and height.");
    return bounds;
}
$("live-inspect-controls").addEventListener("click",guard(async()=>{
    const profile=managedProfiles.find(p=>p.id===$("live-profile").value);
    if(!profile||!nativeGame(profile.game)||$("live-mode").value!=="explore"||liveJob||liveStarting)return;
    const scope=readCaptureRegion(),raw=$("live-capture-region").value;
    const result=await api("profiles/"+profile.id+"/native-controls",{capture_region:scope});
    if($("live-profile").value!==profile.id||$("live-mode").value!=="explore"||$("live-capture-region").value!==raw||liveJob||liveStarting)return;
    const keys=result.eligible_keys.length?result.eligible_keys.join(", "):"none yet";
    const counts=Object.entries(result.observations).map(([key,v])=>key+": "+v[1]+"/"+v[0]+" changed").join(" · ");
    $("live-control-status").textContent=result.matching_sessions+" matching saved sessions / "+result.profile_sessions+" total · "+result.capacity_remaining+" slots remaining · eligible hints: "+keys+(counts?" · "+counts:"");
}));
// Project fixed fields only; new API fields and unrecognized strings never
// become exportable by default. This is diagnostic, not validation of a run.
function nativeRetestSummary(row,setup,version){
    if(!setup||row.id!==setup.job||row.kind!=="native-"+setup.mode||!["complete","cancelled","failed"].includes(row.state))return null;
    const value=row.failure||row.result||{}, telemetry=value.session_telemetry||{};
    const enumeration=(x,values)=>values.includes(x)?x:null;
    const integer=(x,min=0,max=1000000)=>Number.isInteger(x)&&x>=min&&x<=max?x:null;
    const duration=(x,max)=>Number.isFinite(x)&&x>=0&&x<=max?x:null;
    const boolean=x=>typeof x==="boolean"?x:null;
    const counts=(x,keys)=>Object.fromEntries(keys.map(k=>[k,integer(x?.[k])]));
    const modelKinds=["unknown","http","timeout","deadline","cancelled","connection","tls","incomplete_response",
        "budget","response_size","completion_envelope","completion_refused","completion_truncated","invalid_json","action_validation"];
    const dispatch=value.native_dispatch||value.last_native_dispatch;
    const captures=counts(telemetry.captures,["capture","recapture","post_capture"]);
    const effects=counts(telemetry.visual_effects,["paired","changed"]);
    const stop=enumeration(value.stop,["deadline","cancelled","action budget","tick budget","terminal","error",
        "interrupted","deadline before dispatch","cancelled before capture","model abstained","reasoning budget",
        "turn control unchanged","repeated unchanged model action","insufficient time for model request","exploration abstained",
        "exploration action budget","visual stagnation","repeated visual cycle","visual stagnation after scoped taps",
        "visual stagnation after authorized holds",
        "repeated visual cycle after scoped taps","no untested scoped action in visual state"]);
    const errorCode=enumeration(value.error_code,["model_request","recording_disk_full","recording_write_failed",
        "storage_full","capture_blank","capture_obstruction_unknown","capture_obstructed","focus_lost","identity_changed",
        "geometry_changed","geometry_offscreen","geometry_unavailable","dpi_unavailable","input_rejected","stale_capture",
        "physical_modifier","physical_key","physical_button","pointer_target","pointer_changed","input_busy","stopped",
        "stale_or_cancelled","reasoning_timeout","recording_admission_quota","recording_admission_space",
        "recording_admission_unknown","recording_admission_inventory","recording_admission_member","recording_quota",
        "dpi_cleanup","unexpected_failure","x11_display","x11_configuration","x11_target","x11_xtest","x11_format","x11_keyboard"]);
    const report={schema_version:1,source:"dashboard_native_retest_summary",
        app_version:typeof version==="string"&&/^v\d{1,4}\.\d{1,4}\.\d{1,4}$/.test(version)?version.slice(1):null,
        backend:setup.backend,mode:setup.mode,state:row.state,stop,elapsed_seconds:duration(value.elapsed_seconds,120),
        cancel_requested:boolean(row.cancel_requested),watchdog_stop:boolean(value.watchdog_stop),
        recording_complete:boolean(value.recording_complete),
        actions:integer(value.actions),error_code:errorCode,
        stage:enumeration(value.stage,["live_setup","recording_admission","native_setup","native_control_load",
            "watchdog_cleanup","native_scheduler","scheduler_setup","capture","decision","recapture","dispatch","post_capture"]),
        dispatch_refusal:enumeration(value.dispatch_refusal,["cancelled","deadline","proposal_age","capture_age"]),
        capture:{suspect:boolean(value.capture?.quality?.suspect),...captures},
        visual_frame_pairs:effects,
        os_input:dispatch?counts(dispatch,["actions","attempted_events","accepted_events","rejected_events","cursor_verified_moves"]):null,
        game_delivery_verified:false,physical_restart_verified:false,native_qualified:false};
    if(setup.mode==="model"){
        const model=value.model_telemetry,http=model?.http_attempts;
        const recent=(rows,project)=>{
            if(!Array.isArray(rows))return null;
            const tail=rows.slice(-8);
            return tail.every(x=>x&&typeof x==="object"&&!Array.isArray(x))?tail.map(project):null;
        };
        report.model={intent:setup.intent,revalidation_requested:setup.revalidation,requests_budget_requested:setup.requestBudget,
            http_requests:integer(value.http_requests),scheduler_requests:integer(value.reasoning_requests),
            actions:integer(value.reasoning_actions),abstentions:integer(value.model_abstentions),
            repeat_refusals:integer(value.repeat_refusals),insufficient_time:integer(value.insufficient_time),
            reasoning_effort:enumeration(value.reasoning_effort||value.context?.reasoning_config?.effort,["auto","off","low","medium","high"]),
            error_kind:enumeration(value.model_error_kind,modelKinds),error_http_status:integer(value.http_status,100,599),
            attempts_started:integer(http?.started),attempts_completed:integer(http?.completed),
            recent_attempts:recent(http?.recent,r=>({kind:enumeration(r.kind,["success",...modelKinds]),
                status:integer(r.status,100,599),elapsed_ms:duration(r.elapsed_ms,300000)})),
            recent_completions:recent(model?.recent_completions,r=>({
                kind:enumeration(r.kind,["parsed_completion","unexpected",...modelKinds]),attempts:integer(r.attempts),
                elapsed_ms:duration(r.elapsed_ms,300000)})),
            stale_skips:integer(value.stale_skips),
            stale_reasons:counts(value.stale_reasons,["generation","proposal_age","capture_age","geometry","visual_change"])};
    }else{
        const control=value.control_observations;
        report.control_memory={opt_in:setup.controlOptIn,persistence:enumeration(control?.persistence,
                ["committed","already_committed","capacity","empty","skipped","failed"]),
            commit_eligible:boolean(control?.commit_eligible),
            skip_reason:enumeration(control?.skip_reason,["interrupted","incomplete_action_pairs","no_tap_observations"]),
            error:enumeration(control?.persistence_error,["database","storage","invalid_evidence"]),
            matching_prior_sessions:integer(control?.matching_prior_sessions),
            profile_prior_sessions:integer(control?.profile_prior_sessions),
            prior_eligible_keys:Array.isArray(control?.prior_eligible_keys)?integer(control.prior_eligible_keys.length):null,
            observed_tap_keys:control?.session_counts&&typeof control.session_counts==="object"&&!Array.isArray(control.session_counts)
                ?integer(Object.keys(control.session_counts).length):null,
            prior_supported_taps:integer(value.exploration?.prior_supported_taps)};
    }
    return report;
}
let liveRetestSetup=null,liveRetestReport=null;
$("live-download-retest").addEventListener("click",()=>{
    if(!liveRetestReport)return;
    const url=URL.createObjectURL(new Blob([JSON.stringify(liveRetestReport,null,2)+"\n"],{type:"application/json"}));
    const a=document.createElement("a");a.href=url;a.download="cv-play-native-retest.json";a.click();
    setTimeout(()=>URL.revokeObjectURL(url),1000);
});
$("live-form").addEventListener("submit",guard(async()=>{
    if(liveStarting||liveJob)return;
    const profile=managedProfiles.find(p=>p.id===$("live-profile").value);if(!profile)return;
    const mode=$("live-mode").value;
    const selectedWindow=liveWindows.find(w=>(w.hwnd||w.xid)===$("window").value);
    const window=nativeGame(profile.game)&&selectedWindow?
        (profile.game==="windows"?{hwnd:selectedWindow.hwnd,tid:selectedWindow.tid,pid:selectedWindow.pid}:
        {xid:selectedWindow.xid,pid:selectedWindow.pid,process_start_ticks:selectedWindow.process_start_ticks}):null;
    const intent=$("live-model-intent").value;
    const catalog=(mode==="play"||mode==="continuous"||(mode==="model"&&intent==="play"))&&$("live-catalog").value.trim()?JSON.parse($("live-catalog").value):[];
    if(nativeGame(profile.game)&&!window)throw Error("Select an authorized window first");
    const body={profile:profile.id,mode,seconds:Number($("live-seconds").value),window,catalog,authorize:true};
    const region=readCaptureRegion();
    if(region!==null){
        if(catalog.length)throw Error("Remove the full-frame catalog before using a capture region.");
        body.capture_region=region;
    }
    if(mode==="model"){
        if(!profile.model)throw Error("Save model settings first.");
        body.authorize_model=true;body.max_requests=Number($("live-model-requests").value);body.model_target=profile.model;body.model_intent=intent;
        if(intent==="turns"){
            const bounds=readCaptureRegion($("live-turn-region"));
            if(!bounds||bounds[2]-bounds[0]>.30||bounds[3]-bounds[1]>.20)throw Error("Enter bounds for the turn control only.");
            body.turn_region=bounds;
        }
        if(intent==="turns"||$("live-request-timeout").value||$("live-menu-guard").value!=="exact"){
            body.reasoning_options={timeout:Number($("live-request-timeout").value||8),revalidation:intent==="turns"?"guarded_turn":$("live-menu-guard").value};
            if(body.seconds<body.reasoning_options.timeout+3)throw Error("Increase session duration for the selected model wait budget.");
        }
    }
    if(mode==="explore"&&nativeGame(profile.game)){
        body.exploration_options={stagnation_limit:Number($("live-stagnation").value),settle_ms:Number($("live-settle").value)};
        if($("live-remember-controls").checked)body.remember_controls=true;
        const policy=$("live-discovery-policy").value;
        if(policy==="new")body.discovery_checkpoint={slices:Number($("live-discovery-slices").value)};
        if(policy==="resume"){
            const id=$("live-discovery-id").value.trim();
            if(liveDiscovery?.job!==id||liveDiscovery?.profile!==profile.id||
                    !["open","paused"].includes(liveDiscovery.status))throw Error("Inspect a resumable checkpoint before starting.");
            body.discovery_checkpoint={job:id,revision:liveDiscovery.revision};
        }
    }
    if(mode==="continuous"||mode==="learn"){body.episodes=Number($("live-episodes").value);body.actions=Number($("live-actions").value);}
    if(mode==="learn"||mode==="evaluate")body.learning_variant=$("live-learning-variant").value;
    if(mode==="learn")body.authorize_learning=true;
    if(mode==="evaluate"){body.authorize_evaluation=true;body.seconds=10;body.episodes=Number($("live-holdout-episodes").value);body.steps=Number($("live-holdout-steps").value);}
    liveRetestSetup=null;liveRetestReport=null;$("live-retest-export").hidden=true;
    liveStarting=true;$("live-start").disabled=true;$("live-profile").disabled=true;$("live-mode").disabled=true;$("live-learning-variant").disabled=true;
    liveDiscoveryChanged();
    $("live-state").textContent="Starting session…";$("live-report").textContent="";$("live-reasoning").textContent="";$("live-execution").textContent="";$("live-capture").textContent="";$("live-input").textContent="";$("live-learning-progress").textContent="";$("live-telemetry").textContent="";
    try{
        const row=await api("live/start",body);
        if(["windows","linux-x11"].includes(profile.game)&&["model","explore"].includes(mode)){
            const budget=body.max_requests;
            liveRetestSetup={job:row.id,backend:profile.game,mode,controlOptIn:body.remember_controls===true,
                intent:["play","menu","turns"].includes(body.model_intent)?body.model_intent:null,
                revalidation:body.model_intent==="turns"?"guarded_turn":body.reasoning_options?.revalidation||"exact",
                requestBudget:Number.isInteger(budget)&&budget>0&&budget<=10000?budget:null};
        }
        $("live-remember-controls").checked=false;liveJob=row.id;liveSequence=0;clearPreview();
        if(row.discovery_checkpoint?.profile===profile.id){
            liveDiscovery=row.discovery_checkpoint;
            $("live-discovery-id").value=liveDiscovery.job;
            $("live-discovery-policy").value="resume";
            showLiveDiscovery(liveDiscovery);
        }
        liveDiscoveryChanged();
        $("live-state").textContent="Session "+row.id+" started";
        await pollLive();
    }catch(error){
        $("live-state").textContent="Session not started";$("live-report").textContent=error.message;
        throw error;
    }finally{
        liveStarting=false;
        if(!liveJob){liveProfileChanged();}else{liveDiscoveryChanged();}
    }
}));
$("live-stop").addEventListener("click",guard(async()=>{if(liveJob){await api("jobs/"+liveJob+"/cancel",{});$("live-state").textContent="Stop requested";}}));
function showLiveTelemetry(t){
    const r=t.rewards,v=t.visual_effects;
    const c=t.captures;
    $("live-telemetry").textContent=r.known+" known rewards · "+r.unknown+" unknown · "+r.positive+" positive · "+r.negative+" negative · "+r.zero+" zero · "+v.changed+"/"+v.paired+" changed recorded frame pairs (not causal proof)"+(c?" · captures "+c.capture+" / recaptures "+c.recapture+" / post-action "+c.post_capture:"");
}
async function pollLive(){
    clearTimeout(liveTimer);
    const id=liveJob,generation=++liveGeneration;
    if(!id)return;
    try{
        const row=await api("jobs/"+id);
        if(generation!==liveGeneration||id!==liveJob)return;
        const progress=row.progress||{};
        const checkpoint=row.result?.discovery_checkpoint||progress.discovery_checkpoint;
        if(checkpoint?.profile===$("live-profile").value&&$("live-mode").value==="explore"){
            liveDiscovery=checkpoint;
            $("live-discovery-id").value=checkpoint.job;
            $("live-discovery-policy").value="resume";
            showLiveDiscovery(checkpoint);
        }
        liveDiscoveryChanged();
        if(progress.learning){const l=progress.learning;$("live-learning-progress").textContent=(progress.learning_variant||"relative-v1")+" · "+l.trials+" committed trials · "+l.positive+" positive · "+l.qualified_rules+" repeated nonconflicting rules";}
        if(progress.arm)$("live-learning-progress").textContent=(progress.learning_variant||"relative-v1")+" · Paired holdout: episode "+progress.episode+" · "+progress.arm;
        if(progress.reasoning)$("live-reasoning").textContent="Model requests: "+progress.reasoning.http_requests+"/"+progress.reasoning.budget+" · decisions: "+progress.reasoning.decisions;
        if(progress.capture){
            const c=progress.capture,q=c.quality;
            $("live-capture").textContent=c.backend+" · "+(q?q.width+"×"+q.height+" · "+(q.suspect?"SUSPECT: "+q.reason:"nonblank sample"):"quality unavailable");
        }
        if(progress.execution){
            const e=progress.execution;
            if(e.session_telemetry)showLiveTelemetry(e.session_telemetry);
            if(e.stale_reasons)$("live-reasoning").textContent+=" · stale: "+JSON.stringify(e.stale_reasons)+" · revalidated: "+JSON.stringify(e.revalidated);
            if(e.native_dispatch)$("live-input").textContent="OS events accepted: "+e.native_dispatch.accepted_events+"/"+e.native_dispatch.attempted_events+" · game delivery unverified";
            if(e.elapsed_seconds!==undefined)$("live-execution").textContent=e.elapsed_seconds+" s · local "+e.local_actions+" · model "+e.reasoning_actions+" · stale "+e.stale_skips+" · reward "+(e.reward??"unknown")+" · last "+(e.last_action?e.last_action.source+" "+JSON.stringify(e.last_action.action):"none")+" · no automatic promotion";
        }
        $("live-start").disabled=row.state==="running";$("live-stop").disabled=row.state!=="running"||!row.cancellable||row.cancel_requested;
        $("live-profile").disabled=row.state==="running";$("live-mode").disabled=row.state==="running";
        if(row.state==="running")$("live-learning-variant").disabled=true;
        $("live-state").textContent=row.cancel_requested&&row.state==="running"?"Stop requested":progress.stage==="focus-countdown"&&row.state==="running"?"Focus the authorized window now (5 seconds)":row.state+" · "+(progress.actions??0)+" actions"+(progress.episode?" · episode "+progress.episode:"");
        if(row.state==="running"&&!row.cancel_requested&&progress.stage==="finishing")$("live-state").textContent="Finishing session…";
        if(progress.preview_jpeg&&progress.sequence!==liveSequence){
            const bytes=Uint8Array.from(atob(progress.preview_jpeg),c=>c.charCodeAt(0));
            const url=URL.createObjectURL(new Blob([bytes],{type:"image/jpeg"}));
            if(liveUrl)URL.revokeObjectURL(liveUrl);
            liveUrl=url;liveSequence=progress.sequence;
            $("live-frame").src=url;$("live-frame").hidden=false;$("live-placeholder").hidden=true;
        }
        if(row.state==="running"){liveTimer=setTimeout(pollLive,350);return;}
        if(row.result?.http_requests!==undefined)$("live-reasoning").textContent="Model requests: "+row.result.http_requests+" · model actions: "+(row.result.reasoning_actions??0)+(row.result.stale_reasons?" · stale: "+JSON.stringify(row.result.stale_reasons)+" · revalidated: "+JSON.stringify(row.result.revalidated):"");
        const finalModel=row.failure?.model_telemetry||row.result?.model_telemetry;
        if(finalModel?.http_attempts){
            const h=finalModel.http_attempts,last=h.recent.at(-1);
            $("live-reasoning").textContent="HTTP attempts: "+h.completed+"/"+h.started+" completed"+(h.mean_ms==null?"":" · mean "+h.mean_ms+" ms")+(last?" · last "+last.kind+(last.status==null?"":" HTTP "+last.status)+" · "+last.elapsed_ms+" ms":"")+(row.failure?.model_error_kind?" · error "+row.failure.model_error_kind:"");
        }
        if(row.result?.control_observations){
            const c=row.result.control_observations;
            $("live-learning-progress").textContent="Native visual observations: "+c.persistence+(c.skip_reason?" ("+c.skip_reason+")":c.persistence_error?" ("+c.persistence_error+")":"")+" · "+(c.matching_prior_sessions??0)+" matching prior sessions · "+Object.keys(c.session_counts).length+" observed tap keys · "+(row.result.exploration?.prior_supported_taps??0)+" prior-supported taps · no causal or reward proof";
        }else if(row.kind==="native-explore"&&row.state==="complete"){
            $("live-learning-progress").textContent="No persistent control observations requested for this session.";
        }
        if(row.result?.learning_after){const l=row.result.learning_after;$("live-learning-progress").textContent=(row.result.learning_variant||"relative-v1")+" · "+l.trials+" committed trials · "+l.qualified_rules+" repeated nonconflicting rules · no promotion";}
        if(row.result?.metrics){const m=row.result.metrics;const pct=v=>v==null?"n/a":(100*v).toFixed(1)+"%";$("live-learning-progress").textContent=(row.result.learning_variant||"relative-v1")+" · Frozen "+pct(m.frozen.positive_rate)+" vs exploration "+pct(m.exploration.positive_rate)+" positive actions · "+row.result.completed_pairs+" paired episodes · click "+pct(m.frozen.by_kind.click?.positive_rate)+" · drag "+pct(m.frozen.by_kind.drag?.positive_rate)+" · tap "+pct(m.frozen.by_kind.tap?.positive_rate)+" · hold "+pct(m.frozen.by_kind.hold?.positive_rate)+" · mean reward "+(m.frozen.mean_reward?.toFixed(2)??"n/a")+" · terminals "+pct(m.frozen.terminal_rate)+" · "+(row.result.moving_acceptance_passed===true?"fixture thresholds passed":row.result.moving_acceptance_passed===false?"fixture thresholds not passed":"no acceptance verdict");}
        if(row.result?.session_telemetry||row.failure?.session_telemetry)showLiveTelemetry(row.result?.session_telemetry||row.failure.session_telemetry);
        const finalCapture=row.failure?.capture||row.result?.capture;
        if(finalCapture?.quality?.suspect)$("live-capture").textContent="SUSPECT: "+finalCapture.quality.reason+" · "+finalCapture.backend;
        const dispatch=row.failure?.native_dispatch||row.result?.native_dispatch;
        if(dispatch)$("live-input").textContent="OS events accepted: "+dispatch.accepted_events+"/"+dispatch.attempted_events+" · game delivery unverified";
        $("live-report").textContent=JSON.stringify({state:row.state,result:row.result,error:row.error,error_detail:row.error_detail,failure:row.failure},null,2);
        liveRetestReport=nativeRetestSummary(row,liveRetestSetup,$("version").textContent);
        $("live-retest-export").hidden=!liveRetestReport;
        if(row.failure?.diagnostic)notice(row.failure.diagnostic);
        $("live-state").textContent=row.state+" · session ended";
        if(row.result?.stop)$("live-execution").textContent="Stop: "+row.result.stop+" · actions "+(row.result.actions??"unknown")+" · reward "+(row.result.reward??"unknown")+" · no automatic promotion";
        if(row.result?.diagnostic)notice(row.result.diagnostic);
        clearPreview();
    }catch(error){
        if(generation!==liveGeneration||id!==liveJob)return;
        notice("Session status unavailable. Native session may still be active; use F12 in the game.");
        clearPreview();$("live-state").textContent="Connection lost · session state unknown";
        $("live-start").disabled=true;$("live-stop").disabled=false;
        liveTimer=setTimeout(pollLive,1000);return;
    }
    liveJob=null;$("live-stop").disabled=true;liveProfileChanged();
}

let knowledgeGeneration=0,knowledgeProfile=null,validatedCatalog=null,replaySession=null,replayPage=0,replayGeneration=0,replayImageGeneration=0,replayUrl=null;
function resetReplay(){
    ++replayGeneration;++replayImageGeneration;replaySession=null;replayPage=0;
    clearReplayImage();$("timeline").replaceChildren();$("event-detail").textContent="";
    $("replay-status").textContent="Choose a recording.";$("replay-prev").disabled=true;$("replay-next").disabled=true;
}
function clearReplayImage(){
    if(replayUrl)URL.revokeObjectURL(replayUrl);
    replayUrl=null;$("replay-frame").removeAttribute("src");$("replay-frame").hidden=true;$("replay-placeholder").hidden=false;
    $("replay-frame-info").textContent="";
}
function invalidateCatalog(){
    validatedCatalog=null;$("catalog-use").disabled=true;$("catalog-validation").textContent="";
}
function evidenceRow(title,detail){
    const row=document.createElement("div");row.className="evidence-row";
    const strong=document.createElement("strong");strong.textContent=title;
    const small=document.createElement("small");small.textContent=detail;row.append(strong,small);return row;
}
async function refreshKnowledge(){
    const generation=++knowledgeGeneration;
    const id=$("knowledge-profile").value;
    if(id!==knowledgeProfile){
        knowledgeProfile=id;resetReplay();invalidateCatalog();$("catalog-editor").value="";$("version-detail").textContent="";
    }
    const versions=$("versions"),candidates=$("candidates"),evidence=$("evidence"),sessions=$("session-list");
    for(const container of [versions,candidates,evidence,sessions])container.replaceChildren();
    $("knowledge-live-learning").textContent="";$("live-learned-rules-panel").hidden=true;$("live-learned-rules").replaceChildren();$("live-learned-rule-detail").textContent="";
    if(!id){$("knowledge-summary").textContent="Create a profile first.";$("catalog-form").querySelector("button").disabled=true;return;}
    $("catalog-form").querySelector("button").disabled=false;
    const [report,recordings]=await Promise.all([api("profiles/"+id+"/knowledge"),api("profiles/"+id+"/sessions")]);
    if(generation!==knowledgeGeneration)return;
    $("knowledge-summary").textContent="Champion: "+(report.champion===null?"None":"Version "+report.champion)+" · "+report.candidates.length+" recent qualified candidates · "+report.evidence.length+" recent evidence rows";
    if(report.live_learning){
        const summaries=[["relative-v1",report.live_learning,report.live_learning_rules],["mixed-v2",report.mixed_live_learning,report.mixed_live_learning_rules]].filter(([,summary])=>summary);
        $("knowledge-live-learning").textContent=summaries.map(([variant,l])=>variant+": "+l.episodes+" committed episodes · "+l.trials+" trials · "+l.positive+" positive · "+l.nonpositive+" nonpositive · "+l.qualified_rules+" repeated nonconflicting rules · "+l.conflicting_rules+" conflicting rules.").join(" | ")+" Not reviewed champion skills.";
        $("live-learned-rules-panel").hidden=false;
        const rules=$("live-learned-rules");
        if(!summaries.some(([, ,rows])=>rows?.length))rules.textContent="No committed hypotheses.";
        for(const [variant,,rows] of summaries)for(const row of rows||[])rules.append(jobButton(variant+" · "+(row.rule.action?.kind||row.rule.keyboard?.kind||"unknown")+" · "+(row.qualified?"Repeated nonconflicting":"Unqualified or conflicting"),row.positive+" positive / "+row.nonpositive+" nonpositive · "+row.positive_seeds+" distinct positive seeds",()=>{
            if(generation!==knowledgeGeneration)return;
            $("live-learned-rule-detail").textContent=JSON.stringify({variant,...row},null,2);
        }));
    }
    if(!report.versions.length)versions.textContent="No policy versions.";
    for(const row of report.versions)versions.append(jobButton("Version "+row.id,"Score "+row.score+" / "+row.baseline,async()=>{
        const result=await api("profiles/"+id+"/versions/"+row.id);
        if(generation!==knowledgeGeneration)return;
        $("version-detail").textContent=JSON.stringify(result,null,2);
    }));
    if(!report.candidates.length)candidates.textContent="No native-qualified candidates.";
    for(const row of report.candidates)candidates.append(jobButton("Skill · "+row.positive_native_count+" native positive outcomes","Inspect",async()=>{
        $("catalog-editor").value=JSON.stringify([row.skill],null,2);invalidateCatalog();
    }));
    if(!report.evidence.length)evidence.textContent="No evidence yet.";
    for(const row of report.evidence)evidence.append(evidenceRow(row.key+" · "+(row.reward===null?"Unknown reward":String(row.reward))+" · "+row.reward_source,row.hypothesis+" · session "+row.session+" · step "+row.step));
    $("sessions-note").textContent=recordings.truncated?"Showing a bounded recent subset of recordings.":"Recorded sessions";
    if(!recordings.sessions.length)sessions.textContent="No recordings yet.";
    for(const row of recordings.sessions)sessions.append(jobButton(row.id.slice(0,12),new Date(row.modified*1000).toLocaleString(),async()=>{
        resetReplay();replaySession=row.id;await loadTimeline(0);
    }));
}
$("refresh-knowledge").addEventListener("click",guard(async()=>{await loadProfiles();await refreshKnowledge();}));
$("knowledge-profile").addEventListener("change",guard(refreshKnowledge));
$("catalog-editor").addEventListener("input",invalidateCatalog);
$("catalog-form").addEventListener("submit",guard(async()=>{
    const id=knowledgeProfile,text=$("catalog-editor").value;
    const result=await api("profiles/"+id+"/catalog/validate",{skills:JSON.parse(text)});
    if(id!==knowledgeProfile||text!==$("catalog-editor").value)return;
    validatedCatalog={profile:id,skills:result.skills};$("catalog-validation").textContent=JSON.stringify(result,null,2);
    $("catalog-use").disabled=false;
}));
$("catalog-use").addEventListener("click",guard(async()=>{
    const catalog=validatedCatalog;
    if(!catalog||liveJob)throw Error("Stop the active session before preparing a new catalog.");
    await refreshLive();
    if(liveJob||catalog!==validatedCatalog)return;
    $("live-profile").value=catalog.profile;liveProfileChanged();
    $("live-mode").value="play";liveModeChanged();
    $("live-catalog").value=JSON.stringify(catalog.skills,null,2);
    // Show the setup without reloading it; authorization is deliberately reset.
    document.querySelectorAll(".page").forEach(el=>{el.hidden=el.id!=="live";});
    document.querySelectorAll("nav button").forEach(el=>el.classList.toggle("selected",el.dataset.page==="live"));
    notice("Validated catalog copied. Review and authorize the live session separately.");
}));
async function loadTimeline(page){
    const generation=++replayGeneration,id=knowledgeProfile,session=replaySession;
    if(!id||!session)return;
    const report=await api("profiles/"+id+"/sessions/"+session+"/page/"+page);
    if(generation!==replayGeneration||session!==replaySession)return;
    replayPage=page;$("replay-status").textContent=(report.complete_recording?"Complete recording":"Incomplete or ongoing recording")+" · page "+(page+1)+" of "+Math.ceil(report.total/report.page_size)+" · native evidence not independently verified";
    $("replay-prev").disabled=page===0;$("replay-next").disabled=(page+1)*report.page_size>=report.total;
    const timeline=$("timeline");timeline.replaceChildren();
    for(const event of report.events){
        const row=document.createElement("div");row.className="timeline-row";
        const label=document.createElement("span");label.textContent=event.elapsed.toFixed(2)+"s · "+event.event+(event.reward!==undefined?" · "+(event.reward===null?"unknown reward":event.reward)+" ("+event.reward_source+")":"");
        row.append(label);
        const detail=document.createElement("button");detail.className="secondary";detail.textContent="Details";detail.addEventListener("click",()=>{$("event-detail").textContent=JSON.stringify(event,null,2);});row.append(detail);
        for(const [index,digest] of event.frames.entries()){
            const button=document.createElement("button");button.className="secondary";button.textContent="Frame "+(index+1);button.addEventListener("click",guard(()=>showReplayFrame(id,session,digest)));row.append(button);
        }
        timeline.append(row);
    }
}
async function showReplayFrame(id,session,digest){
    const generation=++replayImageGeneration;
    const result=await api("profiles/"+id+"/sessions/"+session+"/frames/"+digest);
    if(generation!==replayImageGeneration||id!==knowledgeProfile||session!==replaySession)return;
    const bytes=Uint8Array.from(atob(result.preview_jpeg),c=>c.charCodeAt(0));
    clearReplayImage();replayUrl=URL.createObjectURL(new Blob([bytes],{type:"image/jpeg"}));
    $("replay-frame").src=replayUrl;$("replay-frame").hidden=false;$("replay-placeholder").hidden=true;
    $("replay-frame-info").textContent=result.dimensions.join(" × ")+" · PNG checksum verified; displayed as JPEG";
}
$("replay-prev").addEventListener("click",guard(()=>loadTimeline(replayPage-1)));
$("replay-next").addEventListener("click",guard(()=>loadTimeline(replayPage+1)));

async function refreshResources(){ $("resources").textContent=JSON.stringify(await api("resources"),null,2); }
$("refresh-resources").addEventListener("click",guard(refreshResources));


function storageSize(bytes){
    const units=["B","KiB","MiB","GiB","TiB"];
    let n=bytes,i=0;
    while(n>=1024&&i<units.length-1){n/=1024;i++;}
    return n.toFixed(i?2:0)+" "+units[i];
}
$("refresh-storage").addEventListener("click",guard(async()=>{
    const button=$("refresh-storage");button.disabled=true;
    $("storage-summary").textContent="Inspecting…";$("storage-detail").textContent="";
    try{
        const report=await api("storage/usage");
        $("storage-summary").textContent=storageSize(report.logical_bytes)+" logical · "+storageSize(report.unique_file_bytes)+" unique file bytes · "+storageSize(report.linked_frame_bytes_saved)+" shared-frame savings · "+report.frame_files+" frame files";
        $("storage-detail").textContent=JSON.stringify(report,null,2);
    }catch(error){$("storage-summary").textContent="Inventory unavailable: "+error.message;throw error;}
    finally{button.disabled=false;}
}));
$("inspect-retention").addEventListener("click",guard(async()=>{
    const button=$("inspect-retention");button.disabled=true;
    $("retention-summary").textContent="Inspecting…";$("retention-detail").textContent="";
    try{
        const report=await api("storage/retention");
        $("retention-summary").textContent=report.review_count+" older complete recordings for review · "+report.protected_sessions+" protected · no deletion authorized. "+report.diagnostic;
        $("retention-detail").textContent=JSON.stringify(report,null,2);
    }catch(error){$("retention-summary").textContent="Retention review unavailable: "+error.message;throw error;}
    finally{button.disabled=false;}
}));

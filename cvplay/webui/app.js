"use strict";
const $=id=>document.getElementById(id);
let token="";
const supplied=new URLSearchParams(location.hash.slice(1)).get("token");
try {
    if(supplied){sessionStorage.setItem("cvplay-token",supplied);}
    token=supplied||sessionStorage.getItem("cvplay-token")||"";
} catch (_) { token=supplied||""; }
if(location.hash)history.replaceState(null,"",location.pathname);
let games=[],selected=null,diagnostic=null,selectionGeneration=0;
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
}
document.querySelectorAll("nav button").forEach(el=>el.addEventListener("click",()=>showPage(el.dataset.page)));
function split(id){return $(id).value.split(",").map(x=>x.trim()).filter(Boolean);}
function gameChanged(){
    const game=games.find(g=>g.id===$("game").value);
    $("native-options").hidden=!game||!game.native;
    $("scope").textContent=game?(game.native?"Choose only the controls authorized for this offline game.":JSON.stringify(game.capabilities)):"";
}
$("game").addEventListener("change",gameChanged);
async function loadProfiles(){
    const rows=await api("profiles");
    const container=$("profiles");container.replaceChildren();
    const select=$("training-profile");const previous=select.value;select.replaceChildren();
    for(const row of rows.filter(r=>r.game!=="windows")){const option=document.createElement("option");option.value=row.id;option.textContent=row.label+" · "+row.game;select.append(option);}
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
async function selectProfile(id){
    const generation=++selectionGeneration;
    const row=await api("profiles/"+id);if(generation!==selectionGeneration)return;selected=row;
    $("profile-detail").hidden=false;$("profile-title").textContent=row.label;
    $("profile-game").textContent=row.game;$("profile-scope").textContent=JSON.stringify(row.capabilities,null,2);
    $("endpoint").value=row.model?.endpoint||"";$("model").value=row.model?.model||"";
}
$("refresh").addEventListener("click",guard(loadProfiles));
$("create-profile").addEventListener("submit",guard(async()=>{
    const game=$("game").value;
    const row=await api("profiles",{label:$("label").value,game,capabilities:game==="windows"?{keys:split("keys"),extended:split("actions"),buttons:split("buttons")}:null});
    $("label").value="";await loadProfiles();await selectProfile(row.id);notice("Profile created");
}));
$("model-form").addEventListener("submit",guard(async()=>{
    if(!selected)return;
    const id=selected.id;
    const row=await api("profiles/"+id+"/model",{model:{endpoint:$("endpoint").value,model:$("model").value}});
    if(selected?.id===id)selected=row;
    notice("Model settings saved; no network request sent");
}));
$("clear-model").addEventListener("click",guard(async()=>{
    if(!selected)return;
    const id=selected.id;await api("profiles/"+id+"/model",{model:null});
    if(selected?.id===id)await selectProfile(id);notice("Model settings cleared");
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

let trainingJob=null,learningRun=null,trainingTimer=null,trainingGeneration=0;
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
    if(generation!==trainingGeneration)return;
    const list=$("training-jobs");list.replaceChildren();
    if(!jobs.length)list.textContent=profile?"No jobs yet.":"Create an offline game profile first.";
    $("training-form").querySelector("button").disabled=!profile;
    for(const row of jobs)list.append(jobButton(row.spec.explorer+" · "+row.completed+"/"+row.spec.iterations,row.state,async()=>{trainingJob={profile,id:row.id};await refreshTraining();}));
    const learning=$("learning-runs");learning.replaceChildren();
    if(!runs.length)learning.textContent="No learning runs yet.";
    for(const row of runs)learning.append(jobButton(row.spec.algorithm,row.state,async()=>{learningRun=row.id;await refreshTraining();}));
    const active=(await api("status")).active_job;
    if(generation!==trainingGeneration)return;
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
$("algorithm").dispatchEvent(new Event("change"));

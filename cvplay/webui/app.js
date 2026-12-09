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

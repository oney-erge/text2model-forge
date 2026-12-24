"use strict";
const $ = id => document.getElementById(id);
const frame = $("unity");
let people, actor, loaded, events, ready=false, playing=false, current=0, previousPhase="", rate=1;
let viewName="body";
let published="", applied="", animation=0, clock=0, stamp=0, pending=false;
let nativePalm=false, jointCells=[], bakeOnly=false;
const drafts=new Map();
const motion=$("motion");
let checked, prior, appliedMotion="";
const say = (msg,error=false) => {
    $("feedback").classList.toggle("error",error);
    $("feedback").textContent=msg;
};
const send = (cmd, value, orbit) => frame.contentWindow.postMessage({forge:"control",cmd,value,...orbit},location.origin);
const duration = () => events.at(-1).end;
function button(text, action) {
    const b=document.createElement("button");
    b.textContent=text;
    b.onclick=action;
    return b;
}
function configureRig(rig) {
    jointCells=[];
    $("drive").hidden=true;
    $("angles").replaceChildren();
    $("joints").hidden=true;
    $("rig").hidden=!rig?.joints;
    if(!rig?.joints) return;
    $("rigSummary").textContent=rig.joints+" finger joints · "+rig.driver;
    $("jointNote").textContent="Waiting for joint angles from Unity.";
}
function showAngles({fingerBones, flexion, digitNames, digitOpening}) {
    if($("rig").hidden || !fingerBones?.length || flexion?.length!==fingerBones.length) return;
    if(!jointCells.length) {
        // Bind to node names. The player can report bones in a different order from the table.
        const drives=digitNames?.length===5 && digitOpening?.length===5;
        $("drive").hidden=!drives;
        for(const finger of ["thumb","index","middle","ring","little"]) {
            const row=document.createElement("tr");
            const label=document.createElement("th");
            label.scope="row";
            label.textContent=finger;
            row.append(label);
            for(let i=1;i<=3;i++) {
                const cell=document.createElement("td");
                const index=fingerBones.indexOf("finger_"+finger+"_"+i);
                row.append(cell);
                jointCells.push({cell,index});
            }
            if(drives) {
                const cell=document.createElement("td");
                row.append(cell);
                jointCells.push({cell,index:digitNames.indexOf(finger),drive:true});
            }
            $("angles").append(row);
        }
        $("joints").hidden=false;
        $("jointNote").textContent="Local rotation from the opening pose."+
            (drives?" Open is the finger control. At 0% the finger is closed.":"");
    }
    for(const {cell,index,drive} of jointCells) {
        const n=drive ? 100*digitOpening?.[index] : flexion[index];
        const value=Number.isFinite(n) ? Math.round(n)+(drive?"%":"°") : "—";
        if(cell.textContent!==value) cell.textContent=value;
    }
}
const guide=$("guide").textContent;
const instructions={
    digit:"Set when one finger moves within grip or release. Use fractions from 0 to 1. For example, 0.5 1 moves it in the second half.",
    links:"Finger segment lengths from base to tip. Enter three fractions that add up to 1.",
    curl:"Bend in the open hand, in degrees. Enter index, middle, ring and little finger angles.",
    fan:"Spread along the handle in degrees. Enter index, middle, ring and little finger angles.",
    oppose:"Thumb angles in degrees. Enter the base angle, tip angle and spread.",
    couple:"As the hand opens from 0 to 1, set when the fingers start opening and when the thumb finishes.",
    exit:"Preferred release direction across the hand, along the shaft and outward. Keep the last value positive.",
    open:"How long the open hand waits beside the handle, in seconds.",
    grip:"Seconds to close the fingers around the handle.",
    retract:"Seconds for the rack to lower once the hand closes.",
    perform:"Speed of the body sequence. Keep 1 for a jump so gravity stays consistent. Use the player’s speed menu for slow motion.",
    release:"Seconds to open the hand. A whole-body performance lets go as soon as the moving fingers clear the exit.",
    drop:"Seconds to simulate the fall. A new duration requires a new trajectory."
};
function explainLine() {
    const code=$("code");
    const index=code.value.slice(0,code.selectionStart).split("\n").length-1;
    const verb=code.value.split("\n")[index].trim().split(/\s+/)[0];
    $("guide").textContent=Object.hasOwn(instructions,verb)?instructions[verb]:guide;
}
// This comparison is a hint only. The server parses and validates the actual score.
function bakedRules(code) {
    const rules=[];
    for(const line of code.split("\n")) {
        const text=line.trim();
        if(!actor.cape && (/^(open|grip|retract|perform)\s/.test(text) || !loaded.performance && /^release\s/.test(text))) continue;
        if(text && !text.startsWith("#")) rules.push(text.replace(/\s+/g," "));
    }
    return rules.join("\n");
}
function editorState() {
    const rebuild=bakeOnly || motion.value!==loaded.source && motion.value!==loaded.performance?.score
        || bakedRules($("code").value)!==bakedRules(loaded.score);
    const canBuild=rebuild && !!actor.rebuild && !bakeOnly;
    $("code").readOnly=motion.readOnly=pending;
    for(const name of ["reset","convert","example","openScore","saveScore","saveGrip","check"])
        $(name).disabled=pending;
    $("apply").disabled=pending || !ready || bakeOnly || rebuild && !actor.rebuild;
    $("download").disabled=pending;
    $("apply").textContent=canBuild?(pending?"Building…":"Build in Unity"):"Apply & play";
    $("apply").classList.toggle("accent",!rebuild || canBuild);
    $("download").classList.toggle("accent",rebuild && !canBuild);
    $("play").disabled=$("seek").disabled=$("restart").disabled=!ready;
    for(const b of $("cameras").children) b.disabled=!ready;
    for(const b of $("digitSteps").querySelectorAll("button")) b.disabled=!ready;
    for(const b of $("actions").querySelectorAll("button")) b.disabled=!ready;
    for(const b of [...$("actors").children,...$("transfer").children]) b.disabled=pending;
    $("transfer").hidden=!motion.value.trim() || !$("transfer").childElementCount;
    return rebuild;
}
function loadClip(clip,score,source,autoplay=false) {
    stop();
    loaded={...clip,score,source,autoplay};
    events=loaded.events;
    applied=score;
    appliedMotion=source;
    ready=nativePalm=false;
    $("aperture").textContent=$("gap").textContent="—";
    $("status").textContent="Loading "+actor.label;
    $("evidence").textContent=(clip.report?"Rebuilt":"Original")+" clip · "+clip.samples+" Unity samples. Maximum finger travel "+(1000*clip.travel).toFixed(1)+" mm. Maximum carried grip drift "+(1000*clip.grip).toFixed(2)+" mm. Development preview.";
    $("limits").replaceChildren(...(clip.performance?.constraints||[]).map(r=>{
        const li=document.createElement("li"),quantity=document.createElement("span");
        quantity.textContent=Number(r.value.toPrecision(3))+" / "+r.limit+" "+r.unit;
        li.append(r.metric,quantity);
        return li;
    }));
    for(const row of clip.measures||[]){
        const li=document.createElement("li"), value=document.createElement("span");
        value.textContent=Number(row.value.toPrecision(3))+row.unit;
        li.append(row.label,value);
        $("limits").append(li);
    }
    $("report").href=clip.report || "/"+actor.id+".json";
    configureRig(clip.handRig);
    loaded.bundle=clip.bundle || "models/"+actor.id+".bundle";
    timeline();
    show(0);
    editorState();
    frame.src="/unity/index.html?asset="+loaded.bundle+"&embed=1";
}
function resetScore() {
    bakeOnly=false;prior=null;
    $("transfer").querySelector("[data-undo]")?.remove();
    $("code").value=applied=published=actor.score;
    motion.value=appliedMotion=actor.performance?.source || "";
    displayPlan(null);
    formatMotion();
    $("code").rows=Math.max(7,Math.min(18,published.trimEnd().split("\n").length+1));
    $("code").setSelectionRange(0,0);
    $("code").scrollTop=0;
    $("guide").textContent=guide;
    if(!ready || loaded.bundle!=="models/"+actor.id+".bundle") loadClip(actor,published,appliedMotion);
    else {
        events=loaded.events;
        timeline();
        editorState();
        jump(0);
    }
    say("");
}
function choose(id) {
    if (pending || actor?.id===id) return;
    stop();
    if(actor) drafts.set(actor.id,{code:$("code").value,source:motion.value,clip:ready?loaded:null});
    actor=people[id];
    viewName="body";
    $("title").textContent=actor.label;
    $("role").textContent=(actor.hand==="hand_l"?"Left":"Right")+" hand · "+actor.shape+(actor.cape?" · cape":"");
    $("portrait").src="/"+id+"/front.png";
    $("description").textContent=actor.brief;
    $("prompt").textContent=actor.prompt;
    for(const v of ["front","profile","back"]) $(v).src="/"+id+"/"+v+".png";
    for(const b of $("actors").children) b.classList.toggle("on",b.dataset.id===id);
    $("engine").textContent="Unity "+actor.engine+" · WebGL";
    $("draftHelp").textContent=actor.rebuild ?
        "Check reads the draft. Build in Unity solves contacts and updates the player. Save GLB exports the draft." :
        "Check reads the draft. Save GLB builds your motion locally. Live rebuilds need the Unity editor.";
    const saved=drafts.get(id);
    $("transfer").replaceChildren();
    for(const target of Object.values(people)){
        if(target.id===id)continue;
        const reuse=button("Try on "+target.label,()=>{
            if(pending || !motion.value.trim())return;
            const text=motion.value,from=actor.label;
            choose(target.id);
            const original=motion.value;
            motion.value=text;
            changed();
            if(original!==text){
                const undo=button("Undo copy",()=>{
                    motion.value=original;
                    undo.remove();changed();
                });
                undo.dataset.undo="1";
                $("transfer").append(undo);
            }
            say("Copied "+from+"’s motion. "+target.label+" keeps the fitted grip. "+
                (actor.rebuild?"Choose "+$("apply").textContent+" to play.":"Save GLB to build this draft."));
        });
        reuse.title="Copy these directions and keep the other character’s grip";
        $("transfer").append(reuse);
    }
    if(saved?.clip){
        prior=null;bakeOnly=false;published=actor.score;
        loadClip(saved.clip,saved.clip.score,saved.clip.source);
    } else resetScore();
    if(saved){
        motion.value=saved.source;$("code").value=saved.code;
        changed();
    }
}
function labelAction(a){
    const word=a.verb || (a.turn?"turn":a.action);
    return word[0].toUpperCase()+word.slice(1)+(a.turn?(a.turn>0?" left ":" right ")+Math.abs(a.turn)+"°":"");
}
function timeline() {
    $("seek").max=duration();
    previousPhase="";
    $("chapters").replaceChildren(...events.map(e=>{
        const label=e.phase==="drop" && loaded.releaseOverlap>0 ? "Settle" : e.phase;
        const b=button(label,()=>{ stop(); jump(e.start); });
        const timing=document.createElement("span");
        b.setAttribute("aria-label",label);
        const seconds=e.end-e.start;
        timing.textContent=e.phase==="perform" ? Number((loaded.buildSeconds/seconds).toFixed(2))+"×" : seconds.toFixed(2)+" s";
        b.append(timing);
        b.title="Jump to "+e.start.toFixed(2)+" s · "+seconds.toFixed(2)+" s duration";
        return b;
    }));
    const actions=$("actions"), perform=events.find(e=>e.phase==="perform");
    actions.replaceChildren();
    actions.hidden=!perform || !loaded.actions?.length;
    if(!actions.hidden){
        actions.append("Body");
        for(const a of loaded.actions){
            const at=perform.start+a.start*(perform.end-perform.start);
            const b=button(labelAction(a),()=>{stop();camera("body");jump(at);});
            b.disabled=!ready;
            b.title=a.id+" · "+at.toFixed(2)+" s";
            b.setAttribute("aria-label","Jump to "+a.id);
            actions.append(b);
        }
    }
    const steps=$("digitSteps");
    const edits=loaded.handRig?.independent?.instructions || [];
    steps.hidden=!edits.length;
    steps.replaceChildren();
    if(edits.length) steps.append("Inspect");
    for(const row of edits) {
        // The receipt is in baked seconds. Map the chosen pose into the
        // currently previewed timeline even after phase retiming.
        const i=events.findIndex(e=>e.phase===row.phase);
        const src=loaded.events[i], dst=events[i];
        const u=((row.interval_s[0]+row.interval_s[1])/2-src.start)/(src.end-src.start);
        const at=dst.start+u*(dst.end-dst.start);
        const label=row.name[0].toUpperCase()+row.name.slice(1)+(row.phase==="grip"?" closes":" opens");
        const b=button(label,()=>{
            stop(); camera("palm"); jump(at);
            $("rig").open=true;
            const code=$("code");
            const line=code.value.split("\n").find(s=>{
                const fields=s.trim().split(/\s+/);
                return fields[0]==="digit" && fields[1]===row.name && fields[2]===row.phase;
            });
            if(line) {
                const begin=code.value.indexOf(line);
                code.focus({preventScroll:true});
                code.setSelectionRange(begin,begin+line.length);
                explainLine();
            }
        });
        b.disabled=!ready;
        b.title="Inspect the loaded move in palm view at "+at.toFixed(2)+" s";
        steps.append(b);
    }
    if(Number.isFinite(loaded.releaseOverlap)){
        const at=events.find(e=>e.phase==="release").end-loaded.releaseOverlap;
        const b=button("Let go",()=>{stop();camera("palm");jump(at);});
        b.title="Inspect the first clear exit at "+at.toFixed(3)+" s";
        b.disabled=!ready;
        steps.hidden=false;
        steps.append(b);
    }
}
function show(seconds) {
    current=Math.min(duration(),Math.max(0,seconds));
    $("time").value=current.toFixed(2)+" / "+duration().toFixed(2);
    $("seek").value=current;
    const i=events.findIndex(e=>current<e.end);
    const key=i===-1?events.length-1:i;
    const e=events[key];
    const u=(current-e.start)/(e.end-e.start);
    const action=e.phase==="perform" ? loaded.actions?.find(a=>u>=a.start-1e-7 && u<a.end-1e-7) : null;
    const phase=loaded.releaseOverlap>0 && e.phase==="drop" ? "Settle" :
        e.phase==="release" && current>=e.end-loaded.releaseOverlap ? "Let go" : e.phase;
    const stage=phase+"/"+(action?.id||"");
    if(previousPhase!==stage) {
        previousPhase=stage;
        $("phase").textContent=action?labelAction(action):phase;
        [...$("actions").children].forEach((b,j)=>b.classList.toggle("on",loaded.actions[j]===action));
        [...$("chapters").children].forEach((b,j)=>{
            b.classList.toggle("on",key===j);
            b.setAttribute("aria-current",key===j?"step":"false");
        });
    }
    if(events===loaded.events) return current;
    const source=loaded.events[key];
    return source.start+(current-e.start)/(e.end-e.start)*(source.end-source.start);
}
function jump(t) {
    const value=show(t);
    clock=current;
    stamp=performance.now();
    send("seek",value);
}
function tick(now) {
    if(!playing) return;
    clock+=Math.min(.085,Math.max(0,(now-stamp)/1000))*rate;
    stamp=now;
    if(clock>duration()+.5) clock=0;
    send("seek",show(clock));
    animation=requestAnimationFrame(tick);
}
function stop() {
    playing=false;
    cancelAnimationFrame(animation);
    $("play").textContent="Play";
    if(ready) send("pause");
}
function play() {
    if(!ready) return;
    if (playing) return stop();
    if(current>=duration()) jump(0);
    $("play").textContent="Pause";
    clock=current; stamp=performance.now(); playing=true;
    animation=requestAnimationFrame(tick);
}
function camera(view) {
    if(!ready) return;
    viewName=view;
    if(view==="palm" && !nativePalm) {
        // Earlier Unity players can orbit the grip but cannot follow the wrist.
        send("camera","hand");
        send("orbit",0,{yaw:actor.hand==="hand_l"?-55:55,pitch:-48});
    } else send("camera",view);
    for(const b of $("cameras").children) {
        b.classList.toggle("on",b.dataset.view===view);
        b.setAttribute("aria-pressed",b.dataset.view===view);
    }
}
function recover(message){
    stop();ready=false;
    if(prior){
        const clip=prior;prior=null;
        loadClip(clip,clip.score,clip.source);
        say(message+" Loading the previous take.",true);
    }else{
        $("status").textContent="Unity stopped";
        editorState();
        say(message+" Reset to reload the original.",true);
    }
}
window.addEventListener("message",e=>{
    const state=e.data;
    if(!actor||e.source!==frame.contentWindow||e.origin!==location.origin||state?.forge!=="state") return;
    if(state.asset && state.asset!==loaded.bundle) return;
    if(state.status==="error") return recover(state.error||"The clip could not load.");
    if(state.status!=="ready"||state.asset!==loaded.bundle) return;
    if(!ready) {
        if(Math.abs(state.duration-loaded.clipSeconds)>.02) {
            return recover("The loaded clip has a different duration.");
        }
        ready=true;
        nativePalm=Array.isArray(state.fingerBones);
        $("status").textContent="Unity ready";
        editorState();
        send("pause");camera(viewName);jump(0);
        prior=null;
        if(loaded.autoplay) {
            loaded.autoplay=false;
            say("Rebuilt clip loaded in Unity. Reset restores the original.");
            play();
        }
    }
    showAngles(state);
    $("aperture").textContent=Math.round(state.opening*100)+"%";
    $("gap").textContent=(state.distance*100).toFixed(1)+" cm";
});
const example="Grip, walk forward 6 steps in 2.4 seconds, turn left 90 degrees in 8 steps over 3.2 seconds, strike, jump, wait 0.65 seconds, then release.";
function formatMotion(){
    const typed=/^\s*(?:#[^\n]*\n\s*)*performance\s/i.test(motion.value);
    motion.classList.toggle("source",typed);
    motion.rows=typed?12:5;
    $("draftLabel").textContent=typed?"Forge performance score":"Directions or Forge score";
    const words=checked?.words && motion.value===checked.score;
    $("convert").textContent=words?"Show words":typed?"Expand score":"Show Forge";
    $("convert").title=words?"Return to your directions":typed?"Fill in defaults and remove comments":"Show the editable score";
}
function displayPlan(data,words){
    const plan=data?.performance;
    checked=plan?{...plan,words}:null;
    $("plan").hidden=!plan;
    if(!plan)return;
    const perform=data.events.find(e=>e.phase==="perform");
    $("planSummary").textContent="Draft · "+data.events.at(-1).end.toFixed(2)+" s with grip and release";
    $("planned").replaceChildren(...plan.phases.map(a=>{
        const tag=document.createElement("li");
        tag.textContent=labelAction(a)+" "+((perform.end-perform.start)*(a.end-a.start)).toFixed(2)+" s";
        tag.title=a.id;
        return tag;
    }));
}
function save(blob,filename){
    const link=document.createElement("a");
    link.href=URL.createObjectURL(blob);link.download=filename;link.click();
    setTimeout(()=>URL.revokeObjectURL(link.href),60000);
}
function saveSource(text,part){
    save(new Blob([text],{type:"text/plain;charset=utf-8"}),actor.id+"-"+part+".forge");
}
function draft(){
    const data={id:actor.id,code:$("code").value,bundle:loaded.bundle};
    if(motion.value || actor.performance) data.performance=motion.value;
    return data;
}
async function post(path,data){
    const response=await fetch(path,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(data)});
    if(!response.ok){
        const error=await response.json();
        if(error.bake)bakeOnly=true;
        throw new Error(error.error || "Check the score.");
    }
    return response;
}
async function check(action){
    if(!actor || pending)return;
    if(!motion.value.trim()){
        say("Enter directions or choose Example first.",true);
        motion.focus();return;
    }
    pending=true;editorState();
    try{
        const response=await post("/performance/check",draft());
        const data=await response.json();
        const words=motion.classList.contains("source")?checked?.words:motion.value;
        displayPlan(data,words);
        if(action==="save"){
            saveSource(motion.classList.contains("source")?motion.value:checked.score,"performance");
            say("Saved the body score. Save the grip separately if you changed it.");
        }else{
            if(action==="convert"){
                motion.value=words && motion.value===checked.score?words:checked.score;
                motion.scrollTop=0;
            }
            say("Score parsed. Contact and motion limits are tested when you build.");
        }
        formatMotion();
    }catch(err){
        displayPlan(null);
        say(err.message,true);
    }finally{pending=false;editorState()}
}
async function submit(exporting){
    if(pending || !actor)return;
    const data=draft(),code=data.code,source=motion.value;
    const original=code===published && source===(actor.performance?.source || "");
    stop();pending=true;
    const rebuild=editorState() && !exporting;
    const message=exporting?"Preparing GLB":rebuild?"Solving motion and importing into Unity":"Checking score";
    say(message+"…");
    const since=performance.now();
    const timer=setInterval(()=>say(message+" · "+Math.floor((performance.now()-since)/1000)+" s"),1000);
    try{
        const response=await post(exporting?"/compile":"/apply",data);
        if(exporting){
            save(await response.blob(),actor.id+(original?"":"-edited")+".glb");
            say(source===loaded.source && code===loaded.score?"GLB ready.":"Draft GLB ready. The player still shows the previous take.");
        }else{
            const review=await response.json();
            bakeOnly=false;
            if(review.bundle){
                say("Unity import passed. Loading the rebuilt clip…");
                prior=loaded;
                loadClip(review,code,source,true);
            }else{
                events=review.events;applied=code;appliedMotion=source;
                timeline();jump(0);play();
                say(code===loaded.score?"Playing the loaded score.":"Previewing the timing. Save GLB to bake it and repeat contact checks.");
            }
        }
    }catch(err){say(err.message+" Previous take unchanged.",true)}
    finally{clearInterval(timer);pending=false;editorState()}
}
function changed(){
    $("transfer").querySelector("[data-undo]")?.remove();
    bakeOnly=false;
    displayPlan(null);formatMotion();
    const rebuild=editorState();
    if($("code").value===applied && motion.value===appliedMotion)say("");
    else if(rebuild)say(actor.rebuild?"Build in Unity to play this draft.":"Save GLB to build and check this draft.");
    else say("Apply to preview the timing. The player still shows the previous take.");
}
$("code").oninput=()=>{explainLine();changed()};
motion.oninput=changed;
$("check").onclick=()=>check("check");
$("convert").onclick=()=>check("convert");
$("saveScore").onclick=()=>check("save");
$("saveGrip").onclick=()=>{if(actor&&!pending)saveSource($("code").value,"grip")};
$("example").onclick=()=>{
    if(!actor || pending)return;
    motion.value=example;changed();motion.focus();motion.select();
};
$("openScore").onclick=()=>{if(actor && !pending)$("file").click()};
$("file").onchange=async e=>{
    const file=e.target.files[0];e.target.value="";
    if(!file || pending || !actor)return;
    const id=actor.id;
    try{
        if(file.size>16384)throw new Error("Choose a short .forge or .txt score.");
        const text=(await file.text()).replace(/\r\n?/g,"\n");
        if(!text.trim() || text.length>4096)throw new Error("Each score needs 1 to 4,096 characters.");
        if(actor.id!==id || pending)return;
        if(/^\s*(?:#[^\n]*\n\s*)*handling\s/i.test(text)){
            $("gripPanel").open=true;$("code").value=text;
        }else motion.value=text;
        changed();
        say("Opened "+file.name+" as a draft.");
    }catch(err){say(err.message,true)}
};
$("code").onselectionchange=$("code").onclick=$("code").onkeyup=explainLine;
$("reset").onclick=()=>{if(pending)return;stop();resetScore();};
$("apply").onclick=()=>submit(false);
$("download").onclick=()=>submit(true);
$("play").onclick=play;
$("seek").oninput=e=>{if(ready)jump(+e.target.value)};
$("speed").onchange=e=>rate=+e.target.value;
$("restart").onclick=()=>{if(!ready)return;stop();jump(0);play()};
$("inspect").onclick=$("photo").onclick=()=>document.querySelector("dialog").showModal();
$("close").onclick=()=>document.querySelector("dialog").close();
$("full").onclick=()=>document.fullscreenElement?document.exitFullscreen():document.querySelector(".stage").requestFullscreen();
for(const b of $("cameras").children)b.onclick=()=>camera(b.dataset.view);
document.addEventListener("keydown",e=>{
    if(e.code==="Space"&&!e.repeat&&!document.querySelector("dialog").open&&
       !["TEXTAREA","INPUT","SELECT","BUTTON","SUMMARY"].includes(e.target.tagName)){
        e.preventDefault();play();
    }
});
fetch("/anatomy/examples").then(r=>{if(r.ok) $("jointInspector").hidden=false;}).catch(()=>{});
fetch("/actors").then(r=>r.json()).then(data=>{
    people=data;
    for(const a of Object.values(data)) {
        const b=button(a.label,()=>choose(a.id));
        b.dataset.id=a.id;$("actors").append(b);
    }
    choose(Object.keys(data)[0]);
}).catch(e=>say("Session unavailable. "+e.message));

"use strict";
const $ = id => document.getElementById(id);
const canvas = $("canvas"), ctx = canvas.getContext("2d");
let examples = [], model, report, source, selected = -1, seconds = 0;
let playing = false, clock = 0, busy = false, hits = [], drag = null, driver;
let yaw, elevation, zoom, scale, width, height, path = [], endpoint, rest, state;
const rad = Math.PI/180, clamp = (x, a, b) => Math.max(a, Math.min(x, b));
const add = (a,b) => a.map((x,i) => x+b[i]);
const sub = (a,b) => a.map((x,i) => x-b[i]);
const mul = (a,s) => a.map(x => x*s);
const dot = (a,b) => a.reduce((r,x,i) => r+x*b[i],0);
const cross = (a,b) => [a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
function norm(a) {
    const length = Math.hypot(...a);
    return length ? mul(a,1/length) : a;
}
function rotate(q,v) {
    const t = mul(cross(q,v),2);
    return add(v,add(mul(t,q[3]),cross(q,t)));
}
function compose(a,b) {
    const x=a.slice(0,3), y=b.slice(0,3);
    return [...add(cross(x,y),add(mul(x,b[3]),mul(y,a[3]))),a[3]*b[3]-dot(x,y)];
}
function slerp(a,b,u) {
    let cos = dot(a,b);
    if (cos < 0) { b=mul(b,-1); cos=-cos; }
    if (cos > .99999) return norm(add(mul(a,1-u),mul(b,u)));
    const theta=Math.acos(cos);
    return mul(add(mul(a,Math.sin(theta*(1-u))),mul(b,Math.sin(theta*u))),1/Math.sin(theta));
}
// Interpolate before composing the tree. A distal tip follows a curved
// path around each pivot even when the two sampled positions are far apart.
function pose(frame, bind=false) {
    const low=Math.floor(frame), high=Math.min(low+1,model.frames-1), u=frame-low;
    const p=[], q=[];
    for(const i of model.order) {
        const joint=model.joints[i], parent=model.parent[i];
        const t=bind ? joint.bind_translation : add(mul(model.position[low][i],1-u),mul(model.position[high][i],u));
        const r=bind ? joint.bind_rotation : slerp(model.rotation[low][i],model.rotation[high][i],u);
        p[i]=parent<0 ? t : add(p[parent],rotate(q[parent],t));
        q[i]=parent<0 ? r : compose(q[parent],r);
    }
    return {p,q, value:(1-u)*model.value[low][selected]+u*model.value[high][selected]};
}
function project(v) {
    const [x,y,z]=sub(v,model.center);
    const a=x*Math.cos(yaw)+y*Math.sin(yaw), b=y*Math.cos(yaw)-x*Math.sin(yaw);
    return [width/2+scale*a,height/2-scale*(b*Math.sin(elevation)+z*Math.cos(elevation)),
            z*Math.sin(elevation)-b*Math.cos(elevation)];
}
function line(points,color,w=1,dashed=false) {
    if(!points.length) return;
    ctx.beginPath();
    for(const p of points) ctx.lineTo(p[0],p[1]);
    ctx.strokeStyle=color;ctx.lineWidth=w;
    if(dashed) ctx.setLineDash([4,5]);
    ctx.stroke();
    if(dashed) ctx.setLineDash([]);
}
function rod(a,b,r,color) {
    const dx=b[0]-a[0],dy=b[1]-a[1],length=Math.hypot(dx,dy);
    if(length<.5) return;
    ctx.save();ctx.translate(a[0],a[1]);ctx.rotate(Math.atan2(dy,dx));
    ctx.beginPath();
    ctx.moveTo(0,-r*.68);ctx.lineTo(.12*length,-r);ctx.lineTo(length,-r*.67);
    ctx.lineTo(length,r*.67);ctx.lineTo(.12*length,r);ctx.lineTo(0,r*.68);ctx.closePath();
    const g=ctx.createLinearGradient(0,-r,0,r);
    for(const [t,c] of [[0,color[0]],[.25,color[1]],[.7,color[2]],[1,color[0]]]) g.addColorStop(t,c);
    ctx.fillStyle=g;ctx.fill();ctx.strokeStyle="#0f192686";ctx.lineWidth=1;ctx.stroke();ctx.restore();
}
function hub(x,y,r,i) {
    const active=i===selected, fixed=model.joints[i].kind==="fixed";
    const g=ctx.createRadialGradient(x-.3*r,y-.36*r,0,x,y,r);
    g.addColorStop(0,active?"#fff6cf":fixed?"#cadaef":"#ccfff5");
    g.addColorStop(.46,active?"#ffc17c":fixed?"#7791ac":"#54d8bb");
    g.addColorStop(1,active?"#b56c32":fixed?"#35495d":"#17857d");
    ctx.beginPath();ctx.arc(x,y,r,0,2*Math.PI);
    ctx.fillStyle=g;ctx.fill();ctx.strokeStyle="#0c2030";ctx.lineWidth=1.4;ctx.stroke();
}
function drawAxis(points) {
    const j=model.joints[selected], p=state.p[selected], [x,y]=points[selected];
    const color="#ffc17c";
    if(j.axis && $("axis").checked) {
        const a=norm(rotate(state.q[selected],j.axis));
        const delta=mul(a,44/scale);
        const start=project(sub(p,delta)), end=project(add(p,delta));
        line([start,end],color,2);
        if(Math.hypot(end[0]-x,end[1]-y)>6){
            const angle=Math.atan2(end[1]-y,end[0]-x);
            const bar=t=>[end[0]-8*Math.cos(t),end[1]-8*Math.sin(t)];
            line([bar(angle-.48),end,bar(angle+.48)],color,2);
        }
        if(j.kind==="revolute" && j.limits) {
            const [lo,hi]=j.limits;
            // Measure the dial from the first outgoing link, in the plane
            // orthogonal to the actual axis, preserving the sign of travel.
            let tangent=null;
            for(const k of model.order) if(model.parent[k]===selected){
                const v=sub(state.p[k],p), projected=sub(v,mul(a,dot(a,v)));
                if(Math.hypot(...projected)>1.e-8) {tangent=norm(projected);break;}
            }
            if(!tangent) tangent=norm(cross(a,Math.abs(a[0])<.8?[1,0,0]:[0,1,0]));
            const across=cross(a,tangent);
            const dial=v=>{
                const t=(v-state.value)*rad;
                return project(add(p,mul(add(mul(tangent,Math.cos(t)),mul(across,Math.sin(t))),37/scale)));
            };
            line(Array.from({length:65},(_,n)=>dial(lo+(hi-lo)*n/64)),color,1.5,true);
            line([[x,y],dial(state.value)],color,2.5);
        } else if(j.kind==="prismatic" && j.limits){
            line(j.limits.map(v=>project(add(p,mul(a,(v-state.value)/1000)))),color,3,true);
        }
    }
    ctx.beginPath();ctx.arc(x,y,14,0,Math.PI*2);ctx.strokeStyle=color;ctx.lineWidth=1.3;ctx.stroke();
    ctx.font='600 12px "Segoe UI",sans-serif';
    const label=j.id+"  "+show(state.value,j);
    const w=Math.min(width-14,ctx.measureText(label).width+18);
    const x0=clamp(x+(x<width/2?33:-33-w),6,width-w-6);
    const y0=clamp(y+(y>height/2?-46:24),49,height-73);
    line([[x,y],[x0+w/2,y0+13]],"#ffce91a8",1);
    ctx.fillStyle="#0d1722eb";ctx.beginPath();ctx.roundRect(x0,y0,w,26,6);ctx.fill();
    ctx.fillStyle=color;ctx.fillText(label,x0+9,y0+17,w-18);
}
function drawSphere(sphere){
    const center=mul(sphere.center_mm,.001), radius=sphere.radius_mm*.001;
    const [x,y]=project(center);
    ctx.beginPath();ctx.arc(x,y,radius*scale,0,2*Math.PI);
    ctx.fillStyle="#ffce9110";ctx.fill();
    ctx.strokeStyle="#ffce91ba";ctx.lineWidth=1.25;ctx.stroke();
    for(let axis=0;axis<3;axis++){
        const ring=Array.from({length:65},(_,k)=>{
            const t=Math.PI*k/32, v=center.slice();
            v[(axis+1)%3]+=radius*Math.cos(t);
            v[(axis+2)%3]+=radius*Math.sin(t);
            return project(v);
        });
        line(ring,"#ffce9180",1,true);
    }
}
function drawTargets(phases,phase){
    const goals=phases[phase]?.targets||[];
    const spheres=new Map();
    for(const g of goals) if(g.sphere) spheres.set(JSON.stringify(g.sphere),g.sphere);
    for(const sphere of spheres.values()) drawSphere(sphere);
    $("target").hidden=!goals.length&&!report.clearances?.length;
    if(!goals.length&&report.clearances?.length){
        const near=report.clearances.reduce((a,b)=>a.measured_mm<b.measured_mm?a:b);
        $("target").textContent="Closest links · "+near.first[0]+" to "+near.second[0]+" · "+
            near.measured_mm.toFixed(1)+" mm between axes at "+(near.frame/model.fps).toFixed(2)+" s";
        $("target").title="Minimum required "+near.minimum_mm.toFixed(1)+" mm. Covers link centerlines at sampled times.";
    }
    if(!goals.length) return;
    const label=spheres.size===1?"Sphere R "+spheres.values().next().value.radius_mm+" mm · ":"";
    const worst=goals.reduce((a,b)=>a.error_mm/a.tolerance_mm>b.error_mm/b.tolerance_mm?a:b);
    $("target").textContent=label+(goals.length>1?goals.length+" tips · worst ":"")+worst.tip+
        " · final error "+worst.error_mm.toFixed(3)+" mm / "+worst.tolerance_mm+" mm allowed";
    $("target").title=goals.map(g=>g.tip+" · "+g.error_mm.toFixed(3)+" mm / "+g.tolerance_mm+" mm").join("\n");
    for(const goal of goals){
        const [x,y]=project(mul(goal.target_mm,.001)), size=goal.sphere?5:10;
        ctx.strokeStyle="#ffce91";ctx.beginPath();ctx.arc(x,y,size,0,2*Math.PI);ctx.stroke();
        line([[x-size-4,y],[x+size+4,y]],"#ffce91");line([[x,y-size-4],[x,y+size+4]],"#ffce91");
    }
}
function render(){
    if(!model) return;
    const frame=clamp(seconds*model.fps,0,model.frames-1);
    state=pose(frame);
    scale=Math.min(width*.45,height*.405)*zoom/model.radius;
    ctx.clearRect(0,0,width,height);
    const origin=model.center;
    const span=model.radius*1.4;
    const ground=-model.radius*.68;
    for(let k=-10;k<=10;k++) {
        const a=span*k/10;
        for(const pts of [[[a,-span,ground],[a,span,ground]],[[-span,a,ground],[span,a,ground]]])
            line(pts.map(v=>project(add(origin,v))),"#7dafcc1b");
    }
    if($("ghost").checked) {
        const ghost=rest.p.map(project);
        model.parent.forEach((p,i)=>{if(p>=0) line([ghost[p],ghost[i]],"#cae5ff63",1.5,true);});
    }
    const points=state.p.map(project);
    const phases=report.phases||[];
    const phase=phases.findIndex(p=>frame<=p.end+1.e-6);
    for(const b of $("poses").children) b.classList.toggle("on",Number(b.dataset.pose)===phase);
    drawTargets(phases,phase);
    if($("trace").checked && path.length>1) {
        line(path.map(project),"#8bffe090",1.7,true);
        const [tx,ty]=points[endpoint];
        ctx.beginPath();ctx.arc(tx,ty,10,0,Math.PI*2);ctx.strokeStyle="#8bffe0";ctx.stroke();
    }
    const queue=[];
    const r=clamp(Math.min(width,height)*zoom*.016,3.5,12);
    model.parent.forEach((p,i)=>{
        const a=points[p], b=points[i];
        if(p>=0) queue.push({z:(a[2]+b[2])*.5,draw:()=>rod(a,b,r,
            p===selected?["#a96a36","#ffe2a8","#ebaa55"]:["#536779","#e8f4ff","#9bb3ca"])});
        queue.push({z:b[2]+r/scale,draw:()=>hub(b[0],b[1],r*(i===selected?1.3:model.joints[i].kind==="fixed"?.85:1.14),i)});
    });
    queue.sort((a,b)=>a.z-b.z).forEach(item=>item.draw());
    drawAxis(points);
    hits=points;
    $("angle").textContent=show(state.value,model.joints[selected]);
    if(driver?.gain) $("driver").textContent=driver.driver+" × "+show(driver.gain,model.joints[selected])+
        " · input "+(state.value/driver.gain).toFixed(3);
    const limits=model.joints[selected].limits;
    if(limits) $("cursor").style.left=percent(state.value,limits);
    $("time").textContent=seconds.toFixed(2)+" / "+model.seconds.toFixed(2);
    $("seek").value=seconds;
}

function resize(){
    const ratio=Math.min(2,window.devicePixelRatio||1);
    width=canvas.clientWidth;height=canvas.clientHeight;
    canvas.width=Math.round(width*ratio);canvas.height=Math.round(height*ratio);
    ctx.setTransform(ratio,0,0,ratio,0,0);
    ctx.lineJoin="round";ctx.lineCap="round";
    render();
}
function setView(name){
    if(name==="fit") name="orbit";
    [yaw,elevation]=({orbit:[-14,64],top:[0,90],front:[0,0],side:[90,0]})[name].map(v=>v*rad);
    zoom=1;
    for(const b of $("views").children) b.classList.toggle("on",b.dataset.view===name);
    render();
}
for(const b of $("views").children) b.onclick=()=>setView(b.dataset.view);
for(const name of ["axis","trace","ghost"]) $(name).onchange=render;
canvas.onpointerdown=e=>{
    if(!model || !e.isPrimary) return;
    canvas.setPointerCapture(e.pointerId);
    drag={x:e.clientX,y:e.clientY,startYaw:yaw,startElevation:elevation,moved:false};
};
canvas.onpointermove=e=>{
    if(!drag||!e.isPrimary) return;
    const dx=e.clientX-drag.x,dy=e.clientY-drag.y;
    if(!drag.moved&&Math.hypot(dx,dy)<4) return;
    drag.moved=true;
    yaw=drag.startYaw-dx*.009;
    elevation=clamp(drag.startElevation+dy*.009,-Math.PI/2,Math.PI/2);
    for(const b of $("views").children) b.classList.toggle("on",b.dataset.view==="orbit");
    render();
};
canvas.onpointerup=e=>{
    if(!drag || !e.isPrimary) return;
    if(!drag.moved){
        const box=canvas.getBoundingClientRect();
        const distances=hits.map(([x,y])=>Math.hypot(x-e.clientX+box.left,y-e.clientY+box.top));
        const best=Math.min(...distances);
        const choices=distances.map((d,i)=>d<=best+1?i:-1).filter(i=>i>=0).sort((a,b)=>hits[b][2]-hits[a][2]);
        if(best<20) chooseJoint(choices[(choices.indexOf(selected)+1)%choices.length]);
    }
    drag=null;
};
canvas.onlostpointercapture=()=>drag=null;
canvas.addEventListener("wheel",e=>{
    if(!model) return;
    e.preventDefault();
    zoom=clamp(zoom*Math.exp(-e.deltaY*.001),.4,5);
    render();
},{passive:false});
function show(x,j) {
    return j.kind==="fixed" ? "Fixed" : Number(x).toFixed(1)+(j.unit==="mm"?" mm":"°");
}
const percent=(v,[lo,hi])=>100*clamp((v-lo)/(hi-lo||1),0,1)+"%";
function measured(i){
    return model.value.reduce(([lo,hi],v)=>[Math.min(lo,v[i]),Math.max(hi,v[i])],[Infinity,-Infinity]);
}
function chooseJoint(i){
    selected=i;
    $("joint").value=String(i);
    const j=model.joints[i], limits=j.limits, extent=measured(i);
    driver=report.axes?.find(a=>a.joint===j.id);
    $("badge").textContent=({fixed:"Fixed",revolute:"Hinge",prismatic:"Slider",ball:"Ball joint"})[j.kind];
    $("driver").textContent=driver?.driver?"Control · "+driver.driver:"Joint · "+j.id;
    const origin=driver?.axis_source==="measured"?"Measured":driver?.axis_source==="geometric"?"Geometric":"Local";
    $("direction").textContent=j.axis?origin+" axis ["+j.axis.map(v=>Number(v.toFixed(3))).join(", ")+"]":"";
    $("meter").hidden=!limits;
    $("low").textContent=limits?show(limits[0],j):"";
    $("high").textContent=limits?show(limits[1],j):"";
    $("used").textContent=j.kind==="fixed"?"Fixed to its parent":"Motion "+show(extent[0],j)+" to "+show(extent[1],j);
    if(limits){
        $("sweep").style.left=percent(extent[0],limits);
        $("sweep").style.width=percent(limits[0]+extent[1]-extent[0],limits);
    }
    const depths=new Map([[i,0]]);
    for(const k of model.order) {
        const p=model.parent[k];
        if(depths.has(p)) depths.set(k,depths.get(p)+Math.hypot(...model.joints[k].bind_translation));
    }
    endpoint=[...depths].sort((a,b)=>b[1]-a[1])[0][0];
    const n=Math.min(160,model.frames-1);
    path=Array.from({length:n+1},(_,k)=>pose((model.frames-1)*k/(n||1)).p[endpoint]);
    $("trace").parentElement.title="World path of "+model.joints[endpoint].id;
    for(const b of $("ranges").children) b.classList.toggle("on",Number(b.dataset.index)===i);
    render();
}
$("joint").onchange=()=>chooseJoint(Number($("joint").value));
function readControl(){
    const phase=report.phases[$("poseEdit").selectedIndex],control=$("controlEdit").value;
    const [lo,hi]=report.controls[control];
    $("amount").min=Math.ceil(lo*100-1e-8);
    $("amount").max=Math.floor(hi*100+1e-8);
    $("amount").value=Math.round(phase.commands[control]*100);
    $("percent").textContent=$("amount").value+"%";
}
function editPose(index,preferred){
    const phase=report.phases[index],prev=report.phases[index-1]?.commands||{};
    $("poseEdit").selectedIndex=index;
    const changed=Object.keys(phase.commands).find(k=>phase.commands[k]!== (prev[k]||0));
    $("controlEdit").value=preferred||changed||Object.keys(phase.commands)[0];
    readControl();
    pause();
    seconds=phase.end/model.fps;
    const axis=report.axes.find(a=>a.driver===$("controlEdit").value);
    const i=model.joints.findIndex(j=>j.id===axis?.joint);
    if(i>=0) chooseJoint(i);else render();
}
$("poseEdit").onchange=()=>editPose($("poseEdit").selectedIndex);
$("controlEdit").onchange=()=>editPose($("poseEdit").selectedIndex,$("controlEdit").value);
$("amount").oninput=()=>{$("percent").textContent=$("amount").value+"%";};
$("change").onclick=()=>{
    const phase=$("poseEdit").value,control=$("controlEdit").value;
    submit("preview",false,true,"set "+control+" in "+phase+" to "+$("amount").value+"%",false,{phase,control});
};
function populate(preview,metrics,keepCamera){
    const last=keepCamera?model?.joints[selected].id:null;
    model=preview;report=metrics;
    seconds=0;selected=0;path=[];endpoint=0;
    rest=pose(0,true);
    $("seek").max=model.seconds;
    $("stats").textContent=report.dof_count+(report.dof_count===1?" axis":" axes")+" · "+
        report.independent_count+(report.independent_count===1?" independent control":" independent controls");
    $("poses").replaceChildren();
    $("poseEdit").replaceChildren();
    $("controlEdit").replaceChildren();
    for(const control of Object.keys(report.controls)) $("controlEdit").append(new Option(control,control));
    for(const [index,phase] of (report.phases||[]).entries()){
        $("poseEdit").append(new Option(phase.phase,phase.phase));
        const b=document.createElement("button");
        b.textContent=phase.phase;
        b.title="Jump to "+(phase.end/model.fps).toFixed(2)+" s";
        b.dataset.pose=index;
        b.onclick=()=>editPose(index);
        $("poses").append(b);
    }
    $("joint").replaceChildren();$("ranges").replaceChildren();
    const first=report.phases[0].commands;
    $("controlEdit").value=Object.keys(first).find(k=>first[k]>0)||Object.keys(first)[0];
    readControl();
    let best=-1, span=-1;
    model.joints.forEach((joint,i)=>{
        const control=report.axes.find(a=>a.joint===joint.id);
        const label=control?control.point+" · "+control.driver:joint.id;
        $("joint").append(new Option(label,i));
        if(joint.kind==="fixed") return;
        const [lo,hi]=measured(i);
        if(hi-lo>span){span=hi-lo;best=i;}
        const button=document.createElement("button");
        button.dataset.index=i;
        for(const title of [label,show(lo,joint)+" – "+show(hi,joint)]){
            const el=document.createElement("span");el.textContent=title;button.append(el);
        }
        button.onclick=()=>chooseJoint(i);
        $("ranges").append(button);
    });
    if(!keepCamera) setView("orbit");
    const find=model.joints.findIndex(j=>j.id===last);
    chooseJoint(find>=0?find:Math.max(best,0));
}
function animate(now){
    if(!playing) return;
    seconds=clamp(seconds+(now-clock)/1000*Number($("speed").value),0,model.seconds);
    clock=now;
    render();
    if(seconds>=model.seconds) pause();
    else requestAnimationFrame(animate);
}
function pause(){
    playing=false;$("play").textContent="Play";
}
function play(){
    if(!model||!model.seconds||playing) return;
    if(seconds>=model.seconds) seconds=0;
    clock=performance.now();
    playing=true;$("play").textContent="Pause";
    requestAnimationFrame(animate);
}
$("play").onclick=()=>playing?pause():play();
$("restart").onclick=()=>{if(model) {seconds=0;render();play();}};
$("seek").oninput=e=>{if(model){pause();seconds=Number(e.target.value);render();}};
function updateState(){
    const stale=source!==$("code").value;
    $("apply").disabled=busy||!$("code").value.trim();
    $("download").disabled=busy||!model||stale;
    $("play").disabled=busy||!model?.seconds;
    $("seek").disabled=$("restart").disabled=$("play").disabled;
    $("example").disabled=$("code").disabled=$("reset").disabled=$("observations").disabled=$("command").disabled=busy;
    $("draftHand").disabled=busy||!$("observations").files.length;
    for(const id of ["poseEdit","controlEdit","amount","change"]) $(id).disabled=busy||!model||stale;
    $("load").disabled=busy;
    $("save").disabled=busy||!$("code").value.trim();
    $("status").textContent=busy?"Compiling":stale?"Edited":"Rig ready";
}
function feedback(message,error=false){
    $("feedback").textContent=message;
    $("feedback").classList.toggle("error",error);
}
async function submit(action,autoplay=false,keepCamera=true,command="",draftHand=false,returnTo=null){
    if(busy) return;
    busy=true;pause();updateState();
    const id=$("example").value, code=$("code").value;
    try{
        const file=$("observations").files[0];
        if(file?.size>1800000) throw new Error("Choose a landmark sequence under 1.8 MB.");
        const observations=file?JSON.parse(await file.text()):undefined;
        const response=await fetch("/anatomy/"+action,{method:"POST",headers:{"Content-Type":"application/json"},
            body:JSON.stringify({id,code,command,observations,draftHand})});
        if(!response.ok) throw new Error((await response.json()).error || "Could not compile this source.");
        if(action==="export"){
            const link=document.createElement("a");
            link.href=URL.createObjectURL(await response.blob());
            link.download=report.asset+".glb";link.click();
            setTimeout(()=>URL.revokeObjectURL(link.href),60000);
            feedback("GLB saved.");
        }else{
            const result=await response.json();
            if(result.error) throw new Error(result.error);
            populate(result.preview,result.report,keepCamera);
            source=$("code").value=result.source;
            if(command) $("command").value="";
            const p=result.report.phases[0];
            const control=!p.targets.length && Object.keys(p.commands).find(k=>p.commands[k]>0);
            $("command").placeholder=control?"set "+control+" in "+p.phase+" to 50%":"rate "+p.phase+" 0.8";
            const example=examples.find(e=>e.id===id);
            $("title").textContent=observations||example.description!==result.report.brief?result.report.asset:example.label || example.id;
            $("description").textContent=result.report.brief;
            feedback("Select a line to see its controls.");
            if(returnTo) editPose(report.phases.findIndex(p=>p.phase===returnTo.phase),returnTo.control);
            if(autoplay) play();
        }
    }catch(err){feedback(err.message+(model?" The last valid preview is still shown.":""),true);}
    finally{busy=false;updateState();}
}
function reset(){
    const example=examples.find(e=>e.id===$("example").value);
    if(!example) return;
    $("description").textContent=example.description||"";
    $("code").value=example.code;
    $("observations").value=$("command").value="";
    submit("preview",false,false);
}
const hints={
    skeleton:"Choose the body and length units for the skeleton.",
    point:"Set the pivot, its parent and coordinates, or reference an observed marker.",
    chain:"Place linked points in order from the root to the endpoint.",
    hinge:"Set the joint, control, local rotation axis, angle limits and gain.",
    slide:"Set the joint, control, local travel axis, displacement limits and gain.",
    clearance:"Set the minimum distance in millimeters between the first branch and every other listed branch.",
    pose:"Give this pose a name, duration and control values.",
    fit:"Use the tracked tip and proximal landmarks to estimate a pivot axis.",
    follow:"Use the measured timing of a fitted joint for this pose and control, forward or reverse.",
    reach:"Set the target position of an endpoint at this pose and its positional tolerance.",
    touch:"Set a sphere center, radius and tolerance in millimeters, then list the contacting tips."
};
function describe(){
    if($("feedback").classList.contains("error")) return;
    const code=$("code");
    const lines=code.value.split("\n");
    const row=code.value.slice(0,code.selectionStart).split("\n").length-1;
    feedback(hints[lines[row]?.trim().split(/\s+/)[0]]||"Apply to evaluate the edited source.");
}
$("example").onchange=reset;
$("load").onclick=()=>$("openFile").click();
$("openFile").onchange=async()=>{
    const file=$("openFile").files[0];
    if(!file) return;
    $("openFile").value="";
    if(file.size>131072) return feedback("Choose Forge source under 128 KB.",true);
    $("code").value=await file.text();
    updateState();feedback("Apply to check this file. Add any needed landmark file first.");
};
$("save").onclick=()=>{
    const link=document.createElement("a");
    link.href=URL.createObjectURL(new Blob([$("code").value],{type:"text/plain"}));
    link.download=(report?.asset||"program")+".forge";link.click();
    setTimeout(()=>URL.revokeObjectURL(link.href),60000);
};
$("draftHand").onclick=()=>submit("preview",true,false,"",true);
$("edit").onsubmit=e=>{e.preventDefault();if($("command").value.trim())submit("preview",true,true,$("command").value);};
$("observations").onchange=()=>{source=null;updateState();feedback("Apply to calibrate from the selected measurements.");};
fetch("/actors").then(r=>r.json()).then(data=>{$("characters").hidden=!Object.keys(data).length;});
$("code").oninput=()=>{feedback("");describe();updateState();};
$("code").onkeyup=$("code").onclick=describe;
$("apply").onclick=()=>submit("preview",true);
$("download").onclick=()=>submit("export");
$("reset").onclick=reset;
new ResizeObserver(resize).observe(canvas);
resize();
fetch("/anatomy/examples").then(res=>res.json()).then(data=>{
    examples=data;
    if(!examples.length) throw new Error("No examples available.");
    for(const e of examples) $("example").append(new Option(e.label||e.id,e.id));
    reset();
}).catch(e=>{feedback(e.message,true);$("status").textContent="Unavailable";});

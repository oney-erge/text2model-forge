import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

const el = id => document.getElementById(id);
const data = JSON.parse(el('payload').textContent);
const titles = ['Original sword', 'Red cape', 'Swap to mace', 'Slower walk', 'Walk, then jump', 'Spiked helmet'];
const compiler = document.documentElement.dataset.compiler;
const parents = data.map((_,i)=>i-1);
const next = new Map(data.slice(1).map((_,i)=>[i,i+1]));
const originalSummary = el('summary').textContent;
const loader = new GLTFLoader(), scene = new THREE.Scene(), cache = new Map();
let index = 0, ticket = 0, asset, clock = 0, playing = true, meshView = false;
const download = (name, bytes) => {
    const a = document.createElement('a');
    a.href = URL.createObjectURL(new Blob([bytes], {type:'application/octet-stream'}));
    a.download = name;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 10000);
};
function bytes(i) {
    return Uint8Array.from(atob(data[i].glb), c => c.charCodeAt(0));
}
function source(i) {
    const d = data[i].program;
    if ([d.brief,...d.phases.map(p=>p.words)].some(s=>/[\r\n\t]/.test(s))) return JSON.stringify(d,null,2);
    const lines = ['asset 1 '+d.asset+' '+JSON.stringify(d.brief)];
    for (const p of d.parts) {
        lines.push(['part',p.id,p.kind,p.parent||'-',p.socket||'-',JSON.stringify(p.shape),p.paint].join(' '));
        for (const region of p.protect) lines.push('protect '+p.id+' '+region);
    }
    for (const p of d.phases) {
        lines.push(['phase',p.id,p.action,p.target,p.seconds,p.rate,JSON.stringify(p.words)].join(' '));
    }
    return lines.join('\n')+'\n';
}
el('save').onclick = () => download(data[index].program.asset+'-'+index+'.glb',bytes(index));
el('download').onclick = () => download(data[index].program.asset+'-'+index+'.forge',source(index));
el('source').onclick = () => {el('full').textContent = source(index); el('info').showModal()};
el('close').onclick = () => el('info').close();
const renderer = new THREE.WebGLRenderer({canvas:el('model'), antialias:true, alpha:true});
renderer.setPixelRatio(Math.min(2,devicePixelRatio));
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.06;
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
const camera = new THREE.OrthographicCamera(-1,1,1,-1,.01,30);
const controls = new OrbitControls(camera,renderer.domElement);
controls.enablePan = false;
controls.enableDamping = true;
controls.minPolarAngle = .35;
controls.maxPolarAngle = 1.7;
controls.minZoom = .7;
controls.maxZoom = 3.5;
controls.autoRotateSpeed = 2.3;
function look(a) {
    controls.autoRotate = false;
    el('spin').textContent = 'Orbit';
    camera.position.set(Math.sin(a)*5,1.05,Math.cos(a)*5);
    controls.target.set(0,0,0);
    camera.zoom = 1;
    camera.updateProjectionMatrix();
    controls.update();
}
function resize() {
    const w = el('view').clientWidth, h = el('view').clientHeight;
    const r = w/h, y = Math.max(1.37,1.09/r);
    Object.assign(camera,{left:-r*y,right:r*y,top:y,bottom:-y});
    camera.updateProjectionMatrix();
    renderer.setSize(w,h,false);
}
new ResizeObserver(resize).observe(el('view'));
resize();
const hemi = new THREE.HemisphereLight(0xe9f6ff,0xc7a68d,1.63);
scene.add(hemi);
function light(x,y,z,color,intensity) {
    const lamp = new THREE.DirectionalLight(color,intensity);
    lamp.position.set(x,y,z);
    scene.add(lamp);
    return lamp;
}
const key = light(-3,5,4,0xffedd8,2.25);
key.castShadow = true;
key.shadow.mapSize.set(1024,1024);
Object.assign(key.shadow.camera,{left:-2,right:2,top:2,bottom:-2});
key.shadow.normalBias = .003;
light(3,1,4,0xc7ddff,1.1);
light(2,3,-3,0xffdaaa,2.8);
const base = new THREE.Mesh(new THREE.PlaneGeometry(12,12),new THREE.ShadowMaterial({opacity:.37}));
base.rotation.x = -Math.PI/2;
base.position.y = -1.096;
base.receiveShadow = true;
scene.add(base);
function showWire() {
    if (!asset) return;
    asset.root.traverse(o => { if (o.isMesh) o.material.wireframe = meshView });
    el('wire').textContent = meshView ? 'Solid' : 'Wireframe';
}
function play(enabled) {
    playing = enabled;
    el('toggle').textContent = playing ? 'Pause' : 'Play';
}
function display() {
    if (!asset) return;
    asset.mixer.setTime(clock);
    // Translate the viewing group to track the root. Do not remove travel from the source clip.
    asset.root.position.z = -asset.body.position.z;
    el('scrub').value = asset.duration ? clock/asset.duration : 0;
    const phase = data[index].report.intervals.find(p=>p.end_s>=clock) || data[index].report.intervals.at(-1);
    el('phase').textContent = phase ? phase.action[0].toUpperCase()+phase.action.slice(1) : 'Static';
    el('clock').textContent = clock.toFixed(2)+' / '+asset.duration.toFixed(2)+' s';
}
async function select(i) {
    if (i<0 || i>=data.length) return;
    const id = ++ticket;
    if (!cache.has(i)) {
        const gltf = await loader.parseAsync(bytes(i).buffer,'');
        const root = gltf.scene;
        root.position.y = -1.09;
        root.traverse(o=>{if(o.isMesh) { o.castShadow=true; o.receiveShadow=true; o.frustumCulled=false }});
        const mixer = new THREE.AnimationMixer(root);
        const clip = gltf.animations[0];
        if (clip) mixer.clipAction(clip).play();
        cache.set(i,{root,mixer,duration:clip?.duration||0,body:root.getObjectByName('body')});
    }
    if (ticket!==id) return;
    if (asset) scene.remove(asset.root);
    index = i;
    asset = cache.get(i);
    el('toggle').disabled = el('scrub').disabled = !asset.duration;
    const name = data[i].program.asset;
    el('title').textContent = name[0].toUpperCase()+name.slice(1);
    el('summary').textContent = i<titles.length ? originalSummary : 'Custom build from v'+parents[i]+' · Stored in this tab';
    scene.add(asset.root);
    clock = i===4 ? (playing ? 2.72 : 3.1667) : 0;
    for (const [j,button] of Array.from(el('steps').children).entries()) {
        button.classList.toggle('active',j===i);
        button.setAttribute('aria-pressed',String(i===j));
    }
    el('undo').disabled = !i;
    el('redo').disabled = !next.has(i);
    el('change').textContent = data[i].change;
    el('id').textContent = 'v'+i+'  /  '+data[i].report.revision.slice(0,10);
    const count = data[i].report.intervals.length;
    const travel = data[i].report.intervals.at(-1)?.end_z || 0;
    el('facts').textContent = data[i].report.triangles.toLocaleString('en-US')+' triangles · '+count+(count===1?' phase':' phases')+' · '+travel.toFixed(2)+' m travel';
    el('status').textContent = 'Drag to rotate  ·  Scroll to zoom';
    showWire();
    look(i===1 ? 2.84 : i===4 ? -.68 : -.35);
    display();
}
for (let i=0;i<titles.length;i++) {
    const btn = document.createElement('button');
    btn.innerHTML = '<span>0'+i+'</span><b>'+titles[i]+'</b>'+(i<2?'<i style="background:'+(i?'#bd1939':'#244dc2')+'"></i>':'');
    btn.onclick = () => select(i);
    el('steps').append(btn);
}
el('front').onclick = () => look(0);
el('back').onclick = () => look(Math.PI);
el('spin').onclick = () => {controls.autoRotate = !controls.autoRotate;el('spin').textContent = controls.autoRotate ? 'Stop orbit' : 'Orbit'};
el('wire').onclick = () => {meshView=!meshView;showWire()};
el('undo').onclick = () => {next.set(parents[index],index);select(parents[index])};
el('redo').onclick = () => select(next.get(index));
el('toggle').onclick = () => play(!playing);
el('scrub').oninput = () => {play(false);clock=Number(el('scrub').value)*(asset.duration-.00001);display()};
let last = performance.now();
function frame(now) {
    const dt = Math.min(.1,(now-last)/1000);
    last = now;
    if (playing && asset?.duration) { clock = (clock+dt)%asset.duration; display() }
    controls.update(dt);
    renderer.render(scene,camera);
    requestAnimationFrame(frame);
}
if (compiler) {
    const code = el('code'), dialog = el('editor'), error = el('editError');
    const reset = () => {
        code.value = source(index);
        el('ask').value = error.textContent = '';
        el('tint').value = data[index].program.parts.find(p=>p.id==='cape')?.paint || '#7144C2';
    };
    el('edit').hidden = false;
    el('ask').hidden = compiler !== 'live';
    el('edit').onclick = () => {
        reset();
        el('editing').textContent = 'Edit character from v'+index;
        dialog.showModal();
    };
    el('reset').onclick = reset;
    el('cancel').onclick = () => dialog.close();
    function replacePart(slot, field, value) {
        const lines = code.value.split('\n');
        const line = lines.findIndex(s=>s.trim().split(/\s+/).slice(0,2).join(' ')==='part '+slot);
        if (line<0) { error.textContent = 'Add the '+slot+' part to the program first.'; return; }
        const words = lines[line].trim().split(/\s+/);
        words[field] = value;
        lines[line] = words.join(' ');
        code.value = lines.join('\n');
        error.textContent = '';
    }
    el('blade').onclick = () => replacePart('weapon',5,'flamberge');
    el('visor').onclick = () => replacePart('head',5,'visor');
    el('spikes').onclick = () => replacePart('helmet',5,'spiked');
    el('tint').oninput = e => replacePart('cape',6,e.target.value);
    el('jump').onclick = () => {
        let n=1;
        while (code.value.includes('phase leap_'+n+' ')) n++;
        code.value = code.value.trimEnd()+'\nphase leap_'+n+' jump body 1 1 "Jump"\n';
        code.scrollTop = code.scrollHeight;
    };
    dialog.oncancel = e => { if(el('compile').disabled) e.preventDefault() };
    el('compile').onclick = async () => {
        if (data.length>=26) {error.textContent='Save your work and reload for another 20 builds.';return}
        const parent=index, request=el('ask').value.trim(), draft=code.value;
        for (const ctl of dialog.querySelectorAll('button,input,textarea')) ctl.disabled=true;
        error.textContent = request ? 'Waiting for the local model…' : 'Building…';
        try {
            const res = await fetch('/compile',{method:'POST',headers:{'Content-Type':'application/json'},
                body:JSON.stringify({source:draft,request})});
            const result = await res.json();
            if (!res.ok) throw Error(result.error||'Build failed');
            if (result.report.revision===data[parent].report.revision) throw Error('Change a part or action before building.');
            const i=data.length, btn=document.createElement('button');
            const before = source(parent).trim().split('\n');
            const after = draft.trim().split('\n');
            const changes = [...before.filter(s=>!after.includes(s)).map(s=>'- '+s),
                ...after.filter(s=>!before.includes(s)).map(s=>'+ '+s)];
            result.change = [...changes,request].filter(Boolean).join('\n') || 'Reordered program';
            btn.innerHTML = '<span>'+String(i).padStart(2,'0')+'</span><b>Custom from v'+parent+'</b>';
            btn.onclick = () => select(i);
            data.push(result);
            parents.push(parent);
            next.set(parent,i);
            el('steps').append(btn);
            await select(i);
            dialog.close();
            btn.scrollIntoView({block:'nearest'});
        } catch (e) { error.textContent = e.message; }
        finally { for (const ctl of dialog.querySelectorAll('button,input,textarea')) ctl.disabled=false; }
    };
}
select(0).then(()=>requestAnimationFrame(frame)).catch(e=>el('status').textContent=e.message);

import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

const el = id => document.getElementById(id);
const data = JSON.parse(el('payload').textContent);
const titles = ['Original sword', 'Red cape', 'Swap to mace', 'Slower walk', 'Walk, then jump', 'Spiked helmet'];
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
el('save').onclick = () => download('Vanguard-'+index+'.glb',bytes(index));
el('download').onclick = () => download('Vanguard-'+index+'.forge',source(index));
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
    el('scrub').value = clock/asset.duration;
    const phase = data[index].report.intervals.find(p=>p.end_s>=clock) || data[index].report.intervals.at(-1);
    el('phase').textContent = phase.action[0].toUpperCase()+phase.action.slice(1);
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
        mixer.clipAction(clip).play();
        cache.set(i,{root,mixer,duration:clip.duration,body:root.getObjectByName('body')});
    }
    if (ticket!==id) return;
    if (asset) scene.remove(asset.root);
    index = i;
    asset = cache.get(i);
    scene.add(asset.root);
    clock = i===4 ? (playing ? 2.72 : 3.1667) : 0;
    for (const [j,button] of Array.from(el('steps').children).entries()) {
        button.classList.toggle('active',j===i);
        button.setAttribute('aria-pressed',String(i===j));
    }
    el('undo').disabled = !i;
    el('redo').disabled = i===data.length-1;
    el('change').textContent = data[i].change;
    el('id').textContent = 'v'+i+'  /  '+data[i].report.revision.slice(0,10);
    const count = data[i].report.intervals.length;
    el('facts').textContent = data[i].report.triangles.toLocaleString('en-US')+' triangles · '+count+(count===1?' phase':' phases')+' · 0.90 m travel';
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
el('undo').onclick = () => select(index-1);
el('redo').onclick = () => select(index+1);
el('toggle').onclick = () => play(!playing);
el('scrub').oninput = () => {play(false);clock=Number(el('scrub').value)*(asset.duration-.00001);display()};
let last = performance.now();
function frame(now) {
    const dt = Math.min(.1,(now-last)/1000);
    last = now;
    if (playing && asset) { clock = (clock+dt)%asset.duration; display() }
    controls.update(dt);
    renderer.render(scene,camera);
    requestAnimationFrame(frame);
}
select(0).then(()=>requestAnimationFrame(frame)).catch(e=>el('status').textContent=e.message);

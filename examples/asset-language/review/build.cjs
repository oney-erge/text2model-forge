// node build.cjs <folder from scripts/armour_demo.py> <new HTML file>
const fs = require('node:fs');
const path = require('node:path');
const crypto = require('node:crypto');
const kit = path.resolve(process.argv[2]);
const read = (p) => fs.readFileSync(path.join(kit,p));
const data = JSON.parse(read('history.json')).revisions.map((r,i)=>{
    const bytes = read(i+'.glb');
    const program = JSON.parse(read(i+'.json'));
    const report = JSON.parse(read(i+'.report.json'));
    const hash = crypto.createHash('sha256').update(bytes).digest('hex');
    if (r.sha256!==hash || report.source_sha256!==hash || report.revision!==r.revision) throw Error('hash mismatch');
    return {glb:bytes.toString('base64'),program,report,
        change:i?fs.readFileSync(path.join(__dirname,'../armour/'+i+'.edit'),'utf8').split(/\r?\n/).slice(1).join('\n').trim():r.request};
});
const three = path.dirname(require.resolve('three'));
const license = fs.readFileSync(path.join(three,'../LICENSE'),'utf8');
const player = require('esbuild').buildSync({
    entryPoints:[path.join(__dirname,'player.js')],bundle:true,minify:true,write:false,
    nodePaths:(process.env.NODE_PATH||'').split(path.delimiter).filter(Boolean),
    legalComments:'inline',banner:{js:'/*!\n'+license+'\n*/'}
}).outputFiles[0].text;
const template = fs.readFileSync(path.join(__dirname,'index.html'),'utf8');
fs.writeFileSync(process.argv[3],template.replace('__DATA__',()=>JSON.stringify(data).replaceAll('<','\\u003c'))
    .replace('__PLAYER__',()=>player.replaceAll('</script','<\\/script')),{flag:'wx'});

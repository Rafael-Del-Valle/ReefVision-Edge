"""Package a checked out release tree with its compiled desktop and application files."""
from pathlib import Path
import json,hashlib,sys,subprocess,os,shutil,zipfile
here=Path(__file__).resolve().parent
src=here.parent
app=(here/'product.txt').read_text('utf8').strip()
names=['ReefVision','ReefVision-Edge','ReefVision-Synthesis']
i=names.index(app)
title=app.replace('-',' ')
version=['2.0.6','1.1.8','1.1.4'][i]
def bundle(target,output):
    output.mkdir(parents=True,exist_ok=True)
    tree=output/'payload'
    tree.mkdir()
    def cp(path,destination):
        destination.parent.mkdir(exist_ok=True,parents=True)
        if path.is_dir():
            shutil.copytree(path,destination,ignore=shutil.ignore_patterns('tests','__pycache__','*.pyc','node_modules','.git'))
        else:
            shutil.copyfile(path,destination)
    desktop=['ReefVision.exe','ReefVision-Edge.exe','ReefVisionSynthesis.exe'][i]
    cp(target/['reefvision-desktop.exe','reefvision-edge-launcher.exe','ReefVisionSynthesis.exe'][i],tree/desktop)
    for name in ['LICENSE','ABOUT.txt','COPYRIGHT','THIRD-PARTY-NOTICES.md','THIRD_PARTY_NOTICES.md','legal']:
        if (src/name).exists():cp(src/name,tree/name)
    for name in ['runtime.py','probe.py','probe.hex','product.txt','cpu.json','cuda.json','converter.json','terms.txt']:
        if (here/name).exists():cp(here/name,tree/name)
    cp(here/'Microsoft-WebView2-SDK-LICENSE.txt',tree/'legal/Microsoft-WebView2-SDK-LICENSE.txt')
    cp(here/'notices',tree/'third-party')
    if i==0:
        cp(target/'reefvision.exe',tree/'automation/reefvision.exe')
        cp(here/'provider-runtime',tree/'app/.desktop/provider-runtime')
        cp(here/'bundled-models',tree/'bundled-models')
        cp(src/'apps/api',tree/'app/apps/api')
        cp(src/'config',tree/'app/config')
    if i==1:
        cp(src/'src/reefvision_edge',tree/'app/reefvision_edge')
        cp(src/'packaging/windows/backend_entry.py',tree/'app/backend_entry.py')
    if i==2:
        cp(src/'synthesis',tree/'app/synthesis')
        cp(here/'preview_server.py',tree/'app/preview_server.py')
    archive=output/'preview.zip'
    with zipfile.ZipFile(archive,'w')as z:
        for f in sorted(t for t in tree.rglob('*')if t.is_file()):
            rel=f.relative_to(tree).as_posix()
            if f.suffix.lower() in ('.whl','.dll','.pyd','.zip','.msi','.cab','.lib','.pt','.onnx','.mp4','.avi') or (f.suffix.lower()=='.exe' and rel not in (desktop,'automation/reefvision.exe')):
                raise ValueError('Unexpected redistributable '+rel)
            z.writestr(zipfile.ZipInfo(rel,(2026,12,21,0,0,0)),f.read_bytes(),zipfile.ZIP_DEFLATED,compresslevel=7)
    std=json.loads((here/'cpu.json').read_bytes())
    if i==1:std.extend(json.loads((here/'converter.json').read_bytes()))
    accel=json.loads((here/'cuda.json').read_bytes())
    def size(data):
        return str((sum(t['size'] for t in data)+999999)//1000000)+' MB'
    values={'SLUG':app,'TITLE':title,'VER':version,'EXE':desktop,'PYURL':std[0]['url'],'PYNAME':std[0]['file'],'PYHASH':std[0]['sha256'],'SIZE':size(std),'GPUSIZE':size(accel),'CPUGB':[6,5,4][i],'GPUGB':[16,12,14][i]}
    template=(here/'Setup.cs').read_text('utf8')
    for k,v in values.items():template=template.replace('@'+k+'@',str(v))
    (output/'Setup.cs').write_text(template,encoding='utf-8-sig')
    csc=Path(os.environ['WINDIR'])/'Microsoft.NET/Framework64/v4.0.30319/csc.exe'
    exe=output/(app+'-'+version+'-preview.1-Setup-x64.exe')
    icon=src/['apps/web/src-tauri','packaging/windows/launcher','desktop'][i]/'icons/icon.ico'
    subprocess.run([csc,'/nologo','/optimize+','/target:winexe','/platform:x64','/debug-','/win32icon:'+str(icon),'/r:System.IO.Compression.dll','/r:System.IO.Compression.FileSystem.dll','/r:Microsoft.CSharp.dll','/resource:preview.zip,preview.zip','/resource:'+str(here/'terms.txt')+',terms.txt','/out:'+exe.name,'Setup.cs'],cwd=output,check=True)
    print(exe,exe.stat().st_size,hashlib.sha256(exe.read_bytes()).hexdigest())
if __name__=='__main__':bundle(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve())

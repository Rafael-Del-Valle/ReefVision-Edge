"""User-initiated installation of independently acquired prerequisites for this preview."""
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import urllib.parse
import zipfile

def hashfile(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

def acquire(entry, local, offline):
    url = entry['url']
    ref = urllib.parse.urlparse(url)
    name = entry['file']
    if ref.scheme != 'https' or ref.hostname not in (
            'www.python.org','files.pythonhosted.org','download.pytorch.org','download-r2.pytorch.org'):
        raise ValueError('Unexpected package publisher')
    if Path(name).name != name or ':' in name:
        raise ValueError('Unexpected input filename')
    target = local / name
    def valid(file):
        return file.is_file() and file.stat().st_size == entry['size'] and hashfile(file) == entry['sha256']
    if target.exists():
        if not valid(target):
            raise ValueError('Hash or length mismatch. Obtain a fresh copy of ' + name)
        return target
    if offline:
        raise FileNotFoundError('Missing offline file ' + name)
    part = local / (name + '.part')
    subprocess.run([str(Path(os.environ['SystemRoot'])/'System32/curl.exe'),'-q','-fsSL',
        '--connect-timeout','30','--speed-time','120','--speed-limit','128','--retry','2',
        '--proto','=https','--proto-redir','=https','-o',str(part),url],check=True)
    if not valid(part):
        raise ValueError('Vendor download failed integrity verification for ' + name)
    part.replace(target)
    return target

def extract(file, site):
    with zipfile.ZipFile(file) as z:
        for info in z.infolist():
            if info.is_dir():
                continue
            parts = info.filename.split('/')
            if parts[0].endswith('.data'):
                if parts[1] not in ('purelib','platlib'):
                    continue
                parts = parts[2:]
            if parts[0].lower() in ('tests','__pycache__'):
                continue
            if any(k in ('','.','..') for k in parts) or ':' in info.filename or '\\' in info.filename:
                raise ValueError('Unsafe component path')
            dest = site.joinpath(*parts)
            dest.parent.mkdir(exist_ok=True, parents=True)
            if dest.exists():
                if z.read(info) != dest.read_bytes():
                    raise ValueError('Conflicting dependency files at ' + str(dest))
                continue
            with z.open(info) as source, dest.open('xb') as out:
                shutil.copyfileobj(source, out, 1024*1024)

def main():
    root = Path(sys.executable).resolve().parent
    role = sys.argv[1]
    app = root.parent / 'app'
    metadata = Path(__file__).resolve().parent
    product = (metadata/'product.txt').read_text('utf8').strip()
    inputs = json.loads((metadata/(role+'.json')).read_bytes())[1:]
    local = Path(sys.argv[2]).resolve()
    offline = sys.argv[3]=='offline'
    site = root / 'packages'
    site.mkdir()
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        jobs = [pool.submit(acquire,t,local,offline) for t in inputs]
        for i, (t, task) in enumerate(zip(inputs,jobs),1):
            print(f"{role.upper()}  {i} of {len(jobs)}    {t['package']} {t['version']}",flush=True)
            extract(task.result(),site)
    lines = ['python312.zip','.','packages','../app']
    if product=='ReefVision':
        lines += ['../app/apps/api']
    (root/'python312._pth').write_text('\n'.join(lines)+'\n',encoding='ascii')
    if product=='ReefVision-Edge' and role!='converter':
        shutil.copyfile(app/'backend_entry.py',root/'backend_entry.py')
        (root/'build-identity.json').write_text(json.dumps({'build_commit':'1.1.8-preview.1','runtime_profile':role}),encoding='ascii')

if __name__=='__main__':
    main()

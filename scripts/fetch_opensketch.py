"""Public archive download with source provenance; only required drawings/JSON extracted."""
import hashlib
import json
import subprocess
import zipfile
from pathlib import Path

BASE='https://repo-sam.inria.fr/d3/OpenSketch/Data/'
FILES=['sketches/sketches_json_first_viewpoint.zip','sketches/sketches_json_second_viewpoint.zip',
       'registration/correspondanciesJSON.zip','registration/camera_parameters.zip']


def main():
    root=Path('data/opensketch');archives=root/'archives';archives.mkdir(parents=True,exist_ok=True)
    previous=json.loads((root/'downloads.json').read_text()) if (root/'downloads.json').exists() else []
    expected={r['url']:r['sha256'] for r in previous};records=[]
    for rel in FILES:
        url=BASE+rel;p=archives/rel.split('/')[-1]
        if not p.exists():
            tmp=p.with_suffix('.partial')
            subprocess.run(['curl','--fail','--location','--silent','--show-error','--max-time','300',url,'-o',str(tmp)],check=True)
            tmp.replace(p)
        sha=hashlib.sha256(p.read_bytes()).hexdigest()
        if url in expected and expected[url]!=sha:raise ValueError('Archive checksum changed: '+url)
        records.append({'url':url,'path':str(p),'bytes':p.stat().st_size,'sha256':sha})
        with zipfile.ZipFile(p) as z:
            for n in z.namelist():
                if n.startswith('__MACOSX/') or not n.endswith(('.json','_concept_opaque.png')):continue
                target=root/'raw'/n
                if not target.resolve().is_relative_to((root/'raw').resolve()):raise ValueError('Unsafe archive path')
                target.parent.mkdir(parents=True,exist_ok=True)
                content=z.read(n)
                if target.exists() and target.read_bytes()!=content:raise ValueError('Existing extracted file changed: '+str(target))
                if not target.exists():target.write_bytes(content)
    (root/'downloads.json').write_text(json.dumps(records,indent=2))
    print('OpenSketch assets ready')


if __name__=='__main__':main()

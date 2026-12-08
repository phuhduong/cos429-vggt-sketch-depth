"""Verify the trained checkpoint changed only the requested depth-head state."""
import hashlib
import json
from pathlib import Path
import torch
from safetensors import safe_open


def main():
    torch.set_num_threads(1)
    root=Path('runs/shape-adaptation');selected=json.loads((root/'selected-run.json').read_text())
    path=Path(selected['checkpoint']);state=torch.load(path,map_location='cpu',weights_only=True,mmap=True)
    changed=[];frozen=0
    with safe_open('data/models/VGGT-1B/model.safetensors',framework='pt',device='cpu') as original:
        assert set(state['model'])==set(original.keys())
        for name,value in state['model'].items():
            same=torch.equal(value,original.get_tensor(name).to(value.dtype))
            if name.startswith('depth_head.'):
                if not same:changed.append(name)
            else:
                assert same, f'Frozen state changed: {name}'
                frozen+=1
    assert changed and state['step']==100 and state['epoch']==4
    h=hashlib.sha256()
    with path.open('rb') as f:
        while chunk:=f.read(16*1024*1024):h.update(chunk)
    result={'checkpoint':str(path),'checkpoint_sha256':h.hexdigest(),'epoch_zero_based':state['epoch'],'steps':state['step'],
        'changed_depth_state_tensors':len(changed),'identical_frozen_state_tensors':frozen,'only_depth_head_changed':True}
    (root/'weights-validation.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))


if __name__=='__main__':main()

"""Fail if tracked or unignored files include restricted local artifact categories."""
from pathlib import Path
import subprocess
import sys


def main():
    root = Path(__file__).resolve().parents[1]
    proc = subprocess.run(['git','ls-files','--cached','--others','--exclude-standard','-z'],cwd=root,check=True,stdout=subprocess.PIPE)
    paths = sorted(set(proc.stdout.decode().split('\0')) - {''})
    allowed = {'datasets/README.md','models/README.md','artifacts/README.md','benchmarks/README.md','benchmarks/song-review.example.json','benchmarks/p0-benchmark.example.json'}
    private_dirs = {'datasets','models','artifacts','benchmarks','.shrota-cache','.venv','venv','build','dist'}
    private_suffix = {'.wav','.mp3','.m4a','.flac','.aac','.ogg','.opus','.aiff','.aif','.webm','.mp4','.pem','.key','.npz','.npy','.pt','.pth','.ckpt','.safetensors','.zip'}
    blocked=[]
    for name in paths:
        path=Path(name)
        if name in allowed or name=='shrota/ranker.npz':continue
        if (path.parts[0] in private_dirs or path.suffix.lower() in private_suffix
                or path.name.startswith('.env') or path.name=='credentials.json'
                or path.suffix.lower()=='.json'):
            blocked.append(name)
        if (root/path).is_symlink():blocked.append(name)
    if blocked:
        print('Review before publishing:\n'+'\n'.join(sorted(set(blocked))),file=sys.stderr);return 1
    print(f'Checked {len(paths)} tracked or unignored paths; no disallowed artifact paths found.')
    return 0


if __name__=='__main__':sys.exit(main())

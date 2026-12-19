"""One-time online download. No downloads in the ROS node."""
import argparse
from pathlib import Path
from huggingface_hub import snapshot_download
from searchdiffusion_universal.models import weights

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    for repo, revision in [
        ('LibreYOLO/LibreOVDEIMm', '50e17820834b315de33a740e35f7fb1448250f34'),
        ('facebook/dinov2-small', 'ed25f3a31f01632728cabb09d1542f84ab7b0056'),
    ]:
        name = repo.split('/')[-1]
        snapshot_download(repo, revision=revision, local_dir=args.root / name,
                          allow_patterns=['config.json', 'model.safetensors', 'NOTICE*', 'LICENSE*', 'README*'])
        print(weights(args.root, name))

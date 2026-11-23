import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(path='configs/bigdata.json'):
    p = Path(path)
    p = p if p.is_absolute() else ROOT / p
    return json.loads(p.read_text(encoding='utf8'))


def local(cfg, *parts):
    """Local output path (reports, models, figures). Created on demand."""
    p = ROOT / cfg['output']
    p = p.joinpath(*parts)
    return p


def source(cfg, *parts):
    return (ROOT / cfg['source']).joinpath(*parts)


def uri(cfg, *parts):
    """Data-lake URI: file:// by default, hdfs:// when use_hdfs is true."""
    base = cfg['storage']['hdfs_root'] if cfg.get('use_hdfs') else cfg['storage']['root']
    if '://' not in base:
        base = (ROOT / base).resolve().as_uri()
    return '/'.join([base.rstrip('/'), *parts])

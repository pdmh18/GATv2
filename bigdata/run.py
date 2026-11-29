"""CLI: python -m bigdata.run [ingest|prepare|features|parity|train|evaluate|all] [--config configs/bigdata.json]  (PaySim)"""
import argparse
import json
import time

import pandas as pd

from . import bundle, clean_split, golden, config, evaluate, features, ingest, models_sklearn, models_spark, parity
from .session import get_spark


def load_meta(cfg):
    return json.loads((config.local(cfg, 'reports') / 'preprocessing.json').read_text(encoding='utf8'))


def train_stage(spark, cfg):
    meta = load_meta(cfg)
    s1, t1, i1 = models_spark.run(spark, cfg, meta)
    s2, t2, i2 = models_sklearn.run(spark, cfg)
    out = config.local(cfg, 'scores')
    out.mkdir(parents=True, exist_ok=True)
    scores = {**s1, **s2}
    for name, df in scores.items():
        df.to_parquet(out / f'{name}.parquet', index=False)
    (config.local(cfg, 'reports') / 'train_meta.json').write_text(json.dumps({'seconds': {**t1, **t2}, 'importance': {**i1, **i2}}, indent=2))


def evaluate_stage(spark, cfg):
    out = config.local(cfg, 'scores')
    scores = {p.stem: pd.read_parquet(p) for p in sorted(out.glob('*.parquet'))}
    if not scores:
        raise SystemExit('No scores found; run the train stage first')
    meta, prep = load_meta(cfg), json.loads((config.local(cfg, 'reports') / 'prepare_report.json').read_text())
    tm = json.loads((config.local(cfg, 'reports') / 'train_meta.json').read_text())
    results = evaluate.evaluate_all(scores)
    details = spark.read.parquet(config.uri(cfg, 'features', 'all')).select('transaction_id', 'step', 'amount', 'type').toPandas()
    best, _ = evaluate.figures(cfg, scores, results, tm['importance'], details)
    evaluate.report(cfg, results, tm['seconds'], best, meta, prep)
    return best


STAGES = {
    'ingest': lambda s, c: ingest.run(s, c),
    'prepare': lambda s, c: clean_split.run(s, c),
    'features': lambda s, c: features.run(s, c),
    'parity': lambda s, c: parity.run(s, c, load_meta(c)),
    'train': train_stage,
    'evaluate': evaluate_stage,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=[*STAGES, 'all', 'bundle', 'golden'])
    ap.add_argument('--config', default='configs/bigdata.json')
    ap.add_argument('--out', default=None, help='bundle stage: output directory')
    ap.add_argument('--model', default='sklearn_hist_gradient_boosting', help='golden stage: scores file to compare with')
    ap.add_argument('--model-version', default='paysim-tabular-v1')
    ap.add_argument('--hdfs', action='store_true', help='store the data lake on HDFS; reports go to <output>-hdfs')
    args = ap.parse_args()
    cfg = config.load(args.config)
    if args.hdfs:
        cfg['use_hdfs'] = True
        cfg['output'] += '-hdfs'
    spark = get_spark(cfg)
    if args.stage == 'golden':
        print(json.dumps(golden.run(spark, cfg, args.model, config.ROOT / args.out if args.out else config.local(cfg, 'golden.json'))))
        spark.stop()
        return
    if args.stage == 'bundle':
        out = config.ROOT / args.out if args.out else config.local(cfg, 'bundle')   # an absolute --out replaces ROOT
        print(json.dumps(bundle.run(spark, cfg, out, args.model_version), indent=1, default=str))
        spark.stop()
        return
    order = list(STAGES) if args.stage == 'all' else [args.stage]
    for stage in order:
        t0 = time.time()
        result = STAGES[stage](spark, cfg)
        print(f'[{stage}] done in {time.time() - t0:.1f}s', flush=True)
        if stage in ('prepare', 'parity') and result:
            print(json.dumps({k: v for k, v in result.items() if k != 'columns'}, indent=2, default=str))
    spark.stop()


if __name__ == '__main__':
    main()

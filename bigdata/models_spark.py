"""Spark MLlib models: LogisticRegression, RandomForest and GBTClassifier with class weights."""
import time

from pyspark.ml import Pipeline
from pyspark.ml.classification import GBTClassifier, LogisticRegression, RandomForestClassifier
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.functions import vector_to_array
from pyspark.sql import functions as F
from pyspark.storagelevel import StorageLevel

from . import config
from .features import feature_names


def load(spark, cfg):
    return spark.read.parquet(config.uri(cfg, 'features', 'all'))


def run(spark, cfg, meta):
    names = feature_names(cfg)
    m = cfg['models']
    df = load(spark, cfg).withColumn('w', F.when(F.col('label') == 1, F.lit(meta['class_weight_positive'])).otherwise(F.lit(1.0)))
    asm = VectorAssembler(inputCols=names, outputCol='features')
    train = df.filter(F.col('split') == 'train').persist(StorageLevel.MEMORY_AND_DISK)
    evaluation = df.filter(F.col('split').isin('validation', 'test'))
    learners = {
        'mllib_logistic_regression': LogisticRegression(featuresCol='features', labelCol='label', weightCol='w', maxIter=100, regParam=1e-4),
        'mllib_random_forest': RandomForestClassifier(featuresCol='features', labelCol='label', weightCol='w', numTrees=m['rf_trees'],
                                                      maxDepth=m['rf_depth'], subsamplingRate=m['rf_subsample'], seed=m['seed']),
        'mllib_gbt': GBTClassifier(featuresCol='features', labelCol='label', weightCol='w', maxIter=m['gbt_iter'], maxDepth=m['gbt_depth'],
                                   stepSize=m['gbt_step'], subsamplingRate=m['gbt_subsample'], seed=m['seed'])}
    scores, seconds, importance = {}, {}, {}
    for name, learner in learners.items():
        t0 = time.time()
        model = Pipeline(stages=[asm, learner]).fit(train)
        seconds[name] = round(time.time() - t0, 1)
        out = (model.transform(evaluation)
               .select('transaction_id', 'split', 'label', vector_to_array('probability')[1].alias('score')))
        scores[name] = out.toPandas()
        if name in ('mllib_random_forest', 'mllib_gbt'):
            importance[name] = dict(zip(names, [float(v) for v in model.stages[-1].featureImportances.toArray()]))
    train.unpersist()
    return scores, seconds, importance

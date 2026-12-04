"""KFP pipeline: preprocess -> train/tune -> evaluate -> [if gate passed] register.

Data flow (typed artifacts):
  preprocess --Dataset--> train --Model--> evaluate --(gate_passed, model_uri)--> register
                 \\______________Dataset_______________/
Compile:  python -m pipelines.kubeflow.pipeline_definition
"""
from kfp import compiler, dsl
from pipelines.kubeflow.components.evaluate_component import evaluate
from pipelines.kubeflow.components.preprocess_component import preprocess
from pipelines.kubeflow.components.register_component import register
from pipelines.kubeflow.components.train_component import train


@dsl.pipeline(name="crop-recommendation-pipeline",
              description="Feature engineering -> tuning/training -> gated evaluation -> registry")
def crop_pipeline(raw_s3_uri: str = "", mlflow_tracking_uri: str = "",
                  models: str = "random_forest,logistic_regression,gradient_boosting,knn"):
    pre = preprocess(raw_s3_uri=raw_s3_uri).set_caching_options(False)
    tr = train(dataset=pre.outputs["dataset"], mlflow_tracking_uri=mlflow_tracking_uri,
               models=models).set_cpu_limit("1500m").set_memory_limit("2G").set_caching_options(False)
    ev = evaluate(model=tr.outputs["model_out"], dataset=pre.outputs["dataset"],
                  mlflow_tracking_uri=mlflow_tracking_uri).set_caching_options(False)
    with dsl.If(ev.outputs["gate_passed"] == "true", name="quality-gate-passed"):
        register(model_uri=ev.outputs["model_uri"], mlflow_tracking_uri=mlflow_tracking_uri)


def compile_pipeline(path: str = "pipelines/kubeflow/compiled_pipeline.yaml") -> str:
    compiler.Compiler().compile(crop_pipeline, package_path=path)
    return path


if __name__ == "__main__":
    print("compiled ->", compile_pipeline())

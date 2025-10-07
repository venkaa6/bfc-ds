#!/usr/bin/env python
"""Define the SageMaker Pipeline used for Dakota outcome modeling."""
from __future__ import annotations

import argparse
from pathlib import Path

import sagemaker
from sagemaker.processing import Processor, ProcessingInput, ProcessingOutput
from sagemaker.sklearn.processing import SKLearnProcessor
from sagemaker.workflow.parameters import ParameterInteger, ParameterString
from sagemaker.workflow.pipeline import Pipeline
from sagemaker.workflow.steps import ProcessingStep


def build_pipeline(
    role_arn: str,
    base_job_prefix: str,
    code_location: str,
    default_start: str,
    default_end: str,
    region_name: str | None = None,
) -> Pipeline:
    session = sagemaker.session.Session()

    processing_instance_type = ParameterString("ProcessingInstanceType", default_value="ml.m5.xlarge")
    processing_instance_count = ParameterInteger("ProcessingInstanceCount", default_value=1)
    start_timestamp = ParameterString("StartTimestamp", default_value=default_start)
    end_timestamp = ParameterString("EndTimestamp", default_value=default_end)

    sklearn_processor: Processor = SKLearnProcessor(
        framework_version="1.2-1",
        instance_type=processing_instance_type,
        instance_count=processing_instance_count,
        role=role_arn,
        base_job_name=base_job_prefix,
        sagemaker_session=session,
    )

    code_location_path = Path(code_location)
    code_path = str(code_location_path / "processing.py")

    step_args = sklearn_processor.run(
        code=code_path,
        arguments=[
            "--start", start_timestamp,
            "--end", end_timestamp,
        ],
        outputs=[
            ProcessingOutput(source="/opt/ml/processing/output", destination=f"s3://{session.default_bucket()}/{base_job_prefix}/output"),
        ],
        inputs=[
            ProcessingInput(source=str(code_location_path), destination="/opt/ml/processing/code"),
        ],
    )

    processing_step = ProcessingStep(name="DakotaOutcomesProcessing", step_args=step_args)

    pipeline = Pipeline(
        name=f"{base_job_prefix}-pipeline",
        parameters=[processing_instance_type, processing_instance_count, start_timestamp, end_timestamp],
        steps=[processing_step],
        sagemaker_session=session,
    )

    return pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--role", required=True, help="IAM role ARN for SageMaker")
    parser.add_argument("--job-prefix", default="dakota-outcomes")
    parser.add_argument("--code-location", default="src")
    parser.add_argument("--start", default="2025-08-12 00:00:00")
    parser.add_argument("--end", default="2025-10-07 00:00:00")
    parser.add_argument("--region", default=None)
    parser.add_argument("--output", default="pipeline_definition.json")
    args = parser.parse_args()

    pipeline = build_pipeline(
        role_arn=args.role,
        base_job_prefix=args.job_prefix,
        code_location=args.code_location,
        default_start=args.start,
        default_end=args.end,
        region_name=args.region,
    )

    definition = pipeline.definition()
    Path(args.output).write_text(definition)
    print(f"Pipeline definition written to {args.output}")


if __name__ == "__main__":
    main()

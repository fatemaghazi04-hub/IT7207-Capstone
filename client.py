import json
import math
import time
import boto3

class WorkshopFailureClient:
    def __init__(self, endpoint_name, region_name=None,
                 preprocessing_path="artifacts/preprocessing.json",
                 metadata_path="artifacts/model_metadata.json"):
        with open(preprocessing_path, "r") as f:
            self.prep = json.load(f)
        with open(metadata_path, "r") as f:
            self.meta = json.load(f)

        self.endpoint_name = endpoint_name
        self.feature_order = self.prep["feature_order"]
        self.type_map = self.prep["type_encoding"]
        self.threshold = float(self.meta["threshold"])
        self.model_version = self.meta["model_version"]
        self.runtime = boto3.client("sagemaker-runtime", region_name=region_name)

    def validate_and_preprocess(self, raw_reading):
        # 1. Check all required fields exist and are not None/empty
        for field in self.feature_order:
            if field not in raw_reading or raw_reading[field] is None or str(raw_reading[field]).strip() == "":
                raise ValueError(f"Client validation error: missing required field '{field}'.")

        # 2. Validate categorical 'Type'
        raw_type = str(raw_reading["Type"]).strip().upper()
        if raw_type not in self.type_map:
            raise ValueError(f"Client validation error: unsupported Type '{raw_reading['Type']}'. Allowed: {list(self.type_map.keys())}.")

        values = [str(self.type_map[raw_type])]

        # 3. Validate numeric fields (must be numeric and finite: no NaN/Inf)
        for field in self.feature_order[1:]:
            val = raw_reading[field]
            if isinstance(val, bool):
                raise ValueError(f"Client validation error: field '{field}' must be numeric, got boolean.")
            try:
                num = float(val)
            except (TypeError, ValueError):
                raise ValueError(f"Client validation error: field '{field}' must be numeric, got '{val}'.")
            if not math.isfinite(num):
                raise ValueError(f"Client validation error: field '{field}' must be finite (no NaN/Inf), got '{val}'.")
            values.append(str(num))

        return ",".join(values)

    def predict(self, raw_reading):
        payload = self.validate_and_preprocess(raw_reading)
        t0 = time.perf_counter()
        response = self.runtime.invoke_endpoint(
            EndpointName=self.endpoint_name,
            ContentType="text/csv",
            Body=payload.encode("utf-8")
        )
        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        body_text = response["Body"].read().decode("utf-8").strip()
        model_score = float(body_text.split(",")[0])
        predicted_class = 1 if model_score >= self.threshold else 0

        return {
            "predicted_class": predicted_class,
            "model_score": round(model_score, 6),  # raw logistic score, NOT calibrated probability
            "threshold_used": self.threshold,
            "model_version": self.model_version,
            "latency_ms": latency_ms
        }

"""
Enterprise Monitoring & CloudWatch-Compatible Observability Layer.
Emits structured JSON telemetry (CloudWatch Logs / EMF format) alongside optional boto3 CloudWatch metrics.
"""

import json
import logging
import time
from datetime import datetime, timezone
from typing import Dict, Any, Optional, List

log = logging.getLogger("Sikander.Monitoring")


class ObservabilityManager:
    """
    Centralizes structured logging, CloudWatch Embedded Metric Format (EMF) events,
    and optional AWS CloudWatch boto3 metric dispatch.
    """

    def __init__(
        self,
        app_env: str = "dev",
        namespace: str = "Sikander/Trading",
        enable_cloudwatch: bool = False,
        region_name: str = "us-east-1"
    ):
        self.app_env = app_env
        self.namespace = namespace
        self.enable_cloudwatch = enable_cloudwatch
        self.region_name = region_name
        self._cw_client: Any = None
        self.metrics_buffer: List[Dict[str, Any]] = []

        if self.enable_cloudwatch:
            try:
                import boto3
                self._cw_client = boto3.client("cloudwatch", region_name=self.region_name)
                log.info(f"CloudWatch client initialized (namespace={self.namespace}, region={self.region_name})")
            except Exception as e:
                log.warning(f"CloudWatch client unavailable (falling back to structured local EMF logs): {e}")
                self._cw_client = None

    def emit_event(self, component: str, event: str, payload: Dict[str, Any], level: str = "INFO") -> Dict[str, Any]:
        """Emits a CloudWatch-ready structured JSON log event."""
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "env": self.app_env,
            "component": component,
            "event": event,
            "level": level,
            "payload": payload,
        }
        serialized = json.dumps(record, default=str)
        if level == "ERROR":
            log.error(f"[OBS] {serialized}")
        elif level == "WARNING":
            log.warning(f"[OBS] {serialized}")
        else:
            log.debug(f"[OBS] {serialized}")
        return record

    def emit_metric(self, name: str, value: float, unit: str = "None", dimensions: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
        """Publishes a CloudWatch metric (or EMF structured event if offline/disabled)."""
        dims = {"Environment": self.app_env}
        if dimensions:
            dims.update(dimensions)

        metric_entry = {
            "timestamp": int(time.time() * 1000),
            "namespace": self.namespace,
            "metric": name,
            "value": float(value),
            "unit": unit,
            "dimensions": dims,
        }
        self.metrics_buffer.append(metric_entry)
        if len(self.metrics_buffer) > 500:
            self.metrics_buffer.pop(0)

        if self._cw_client is not None:
            try:
                self._cw_client.put_metric_data(
                    Namespace=self.namespace,
                    MetricData=[{
                        "MetricName": name,
                        "Dimensions": [{"Name": k, "Value": str(v)} for k, v in dims.items()],
                        "Value": float(value),
                        "Unit": unit,
                    }]
                )
            except Exception as e:
                log.warning(f"CloudWatch PutMetricData error: {e}")

        return metric_entry

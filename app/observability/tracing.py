
import os
from phoenix.otel import register
from openinference.instrumentation.groq import GroqInstrumentor


def setup_tracing():

    endpoint = os.getenv(
        "PHOENIX_COLLECTOR_ENDPOINT",
        "http://localhost:6006"
    )

    project_name = os.getenv(
        "PHOENIX_PROJECT_NAME",
        "legal-rag"
    )

    tracer_provider = register(
        project_name=project_name,
        endpoint=f"{endpoint}/v1/traces",
        protocol="http/protobuf",
    )

    GroqInstrumentor().instrument(
        tracer_provider=tracer_provider
    )

    return tracer_provider

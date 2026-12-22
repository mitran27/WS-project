"""DecisionRanker: candidate-aware passage reranking with calibrated list decisions.

The package is split over two folders, both on sys.path: inference/decisionranker (model, decision rule, answer
engine, data, evaluation) and training/decisionranker (training, teachers, students, pipelines)."""
from pkgutil import extend_path

__path__ = extend_path(__path__, __name__)

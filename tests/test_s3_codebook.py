import pytest

torch = pytest.importorskip("torch")

from compiler.codebook.vq import VectorQuantizer
from compiler.data.adapters.synthetic import generate
from compiler.data.teacher_retention import heuristic_labels
from compiler.encoder.backbone import Backbone
from compiler.encoder.retention import RetentionHead
from compiler.train.s1_retention import S1Example
from compiler.train.s3_codebook import S3Config, S3Trainer


def build_examples(backbone, n=24):
    triples = generate(n=n, seed=3)
    examples = []
    for t in triples:
        full_text = t.query + " " + " ".join(t.candidates)
        enc = backbone.tokenizer(full_text, return_offsets_mapping=True, truncation=True, max_length=512)
        labels = heuristic_labels(full_text, t.accepted, enc["offset_mapping"])
        examples.append(S1Example(text=full_text, labels=labels))
    return examples


def test_s3_trainer_runs_and_reports_diagnostics():
    backbone = Backbone(device="cpu")
    retention = RetentionHead(hidden_size=backbone.hidden_size)
    vq = VectorQuantizer(num_codes=8, code_dim=backbone.hidden_size, ema_decay=0.9)
    trainer = S3Trainer(backbone, retention, vq, S3Config(epochs=2, batch_size=6))

    examples = build_examples(backbone)
    diagnostics = trainer.fit(examples)

    assert len(diagnostics) == 2
    for d in diagnostics:
        assert d.mean_retention_loss >= 0
        assert d.mean_vq_loss >= 0
        assert d.perplexity > 0
        assert len(d.usage_histogram) == 8


def test_s3_trainer_projects_mismatched_dims():
    backbone = Backbone(device="cpu")
    retention = RetentionHead(hidden_size=backbone.hidden_size)
    vq = VectorQuantizer(num_codes=8, code_dim=16)  # deliberately != hidden_size
    trainer = S3Trainer(backbone, retention, vq, S3Config(epochs=1, batch_size=6, warmup_kmeans=False))

    examples = build_examples(backbone, n=12)
    diagnostics = trainer.fit(examples)
    assert len(diagnostics) == 1


def test_epoch_diagnostics_collapse_heuristic():
    from compiler.train.s3_codebook import EpochDiagnostics

    healthy = EpochDiagnostics(0, 0.1, 0.1, perplexity=6.0, usage_histogram=[1.0] * 8)
    collapsed = EpochDiagnostics(0, 0.1, 0.1, perplexity=1.0, usage_histogram=[1.0] * 8)
    assert not healthy.is_collapsed()
    assert collapsed.is_collapsed()

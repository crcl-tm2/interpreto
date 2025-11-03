import os

import pytest
import torch
from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer

from interpreto import Granularity, Occlusion
from interpreto.attributions.metrics.sensibility import SensibilityMax
from interpreto.attributions.perturbations.l_infinity_ball_perturbation import (
    LinfinityBallPerturbator,
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

ALL_MODEL_LOADERS = {
    "hf-internal-testing/tiny-random-bert": AutoModelForSequenceClassification,
    "hf-internal-testing/tiny-random-gpt2": AutoModelForCausalLM,
}


CI_MODEL_LOADERS = [
    "hf-internal-testing/tiny-random-bert",
    "hf-internal-testing/tiny-random-gpt2",
]

test_cases = [
    {
        "task": "classification",
        "metric_class": SensibilityMax,
        "granularity": Granularity.TOKEN,
        "n_perturbations": 10,
        "perturb_radius": 0.02,
        "expected_results": {
            "perturbator_type": LinfinityBallPerturbator,
            "expected_auc": 0.505163,
            "scores_shape": [(11, 1), (11, 1), (11, 1)],
        },
    },
]


def is_ci() -> bool:
    return os.getenv("GITHUB_ACTIONS", "").lower() == "true"


@pytest.mark.parametrize("model_name", CI_MODEL_LOADERS)
@pytest.mark.parametrize("metric_test_case", test_cases)
def test_sensibility_metric(model_name, sentences, metric_test_case):
    """Test the sensibility metric with various configurations."""

    # Test are too memory heavy for the CI, hence we only run them on a subset of models:
    if is_ci() and model_name not in CI_MODEL_LOADERS:
        pytest.skip(f"Model {model_name} not available on CI")

    model_loader = ALL_MODEL_LOADERS[model_name]

    model = model_loader.from_pretrained(model_name).to(DEVICE)
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    assert model is not None, f"Model loading failed {model_name}"
    assert tokenizer is not None, f"Tokenizer failed to load for {model_name}"

    metric_class = metric_test_case["metric_class"]
    granularity = metric_test_case["granularity"]
    n_perturbations = metric_test_case["n_perturbations"]
    perturb_radius = metric_test_case["perturb_radius"]
    expected_results = metric_test_case["expected_results"]

    torch.manual_seed(0)

    metric = metric_class(
        model=model,
        tokenizer=tokenizer,
        granularity=granularity,
        n_perturbations=n_perturbations,
        perturb_radius=perturb_radius,
    )

    explainer = Occlusion(model, tokenizer, granularity=granularity)
    attributions = explainer.explain(sentences)
    auc, metric_scores = metric.evaluate(attributions)

    assert auc == pytest.approx(expected_results["expected_auc"])
    assert [s.shape for s in metric_scores] == expected_results["scores_shape"]

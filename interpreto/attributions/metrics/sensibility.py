from __future__ import annotations

import itertools
from collections.abc import Iterable
from typing import Any

import numpy as np
import torch
from transformers.tokenization_utils import PreTrainedTokenizer

from interpreto.attributions.aggregations.base import SumAggregator
from interpreto.attributions.base import AttributionExplainer, AttributionOutput, MultitaskExplainerMixin
from interpreto.attributions.perturbations.l_infinity_ball_perturbation import (
    LinfinityBallPerturbator,
)
from interpreto.commons.generator_tools import split_iterator
from interpreto.commons.granularity import Granularity
from interpreto.model_wrapping.inference_wrapper import InferenceModes
from interpreto.typing import TensorMapping


class SensibilityMax(MultitaskExplainerMixin, AttributionExplainer):
    def __init__(
        self,
        model: Any,
        tokenizer: PreTrainedTokenizer,
        batch_size: int = 4,
        granularity: Granularity = Granularity.TOKEN,
        device: torch.device | None = None,
        n_perturbations: int = 100,
        perturb_radius: float = 0.02,
    ):
        model, replace_token_id = self._set_tokenizer(model, tokenizer)

        super().__init__(
            model=model,
            tokenizer=self.tokenizer,
            batch_size=batch_size,
            device=device,
            perturbator=LinfinityBallPerturbator(
                inputs_embedder=model.get_input_embeddings(),
                n_perturbations=n_perturbations,
                perturb_radius=perturb_radius,
            ),
            aggregator=SumAggregator(),
            granularity=granularity,
            inference_mode=InferenceModes.SOFTMAX,
            use_gradient=False,
        )

    def explain(*args, **kwargs):  # type: ignore (incoherent override)
        """This method, inherited from AttributionExplainer, is not implemented for Insertion and Deletion metrics."""

        raise NotImplementedError(
            "Insertion and Deletion metrics do not support `explain` method. "
            "Use the `evaluate` method to evaluate the deletion metric."
        )

    def evaluate(self, attributions_outputs: Iterable[AttributionOutput]) -> tuple[float, list[np.ndarray]]:
        """
        Evaluates the sensibility metric based on the provided attributions.
        Args:
            attributions_outputs (Iterable[AttributionOutput]): Outputs from the attribution method.
        Returns:
            tuple: A tuple containing:
                - the average AUC score across all attributions
                - a list of scores for each sequence, where each element is a numpy array of scores.
        """

        # Assert that the granularity of all attributions is the same as the granularity of the deletion.
        grans = [a.granularity for a in attributions_outputs]
        if not all(g == self.granularity for g in grans):
            raise ValueError(
                f"All attributions must have the same granularity as the insertion/deletion metric. "
                f"Expected {self.granularity} for all attributions."
                "If you need to use attributions with different granularities, please raise an issue on GitHub."
            )

        # Perturb inputs
        def pertubation_generator(attributions_outputs):
            for i, a in enumerate(attributions_outputs):
                for target, attrib in zip(a.targets, a.attributions, strict=True):
                    pert, mask = self.perturbator.perturb_embeds(a.model_inputs_to_explain.to(self.device))
                    yield i, pert, target.to(self.device)

        attrib_idx_gen: Iterable[int]
        pert_generator: Iterable[TensorMapping]
        target_generator: Iterable[torch.Tensor | None]
        attrib_idx_gen, pert_generator, target_generator = split_iterator(pertubation_generator(attributions_outputs))

        # Compute the score on perturbed inputs
        scores: Iterable[torch.Tensor] = self.get_scores(pert_generator, target_generator)

        # Group scores by attribution (i.e. all targets of the same sentence are grouped together)
        grouped_scores: list[torch.Tensor] = []
        for _, score in itertools.groupby(zip(attrib_idx_gen, scores, strict=True), key=lambda x: x[0]):
            grouped_scores.append(torch.stack([s.squeeze(dim=-1) for _, s in score], dim=0))

        # Compute AUC using trapezoidal rule
        scores_np: list[np.ndarray] = [s.cpu().numpy() for s in grouped_scores]
        aucs = []
        for s in scores_np:
            auc = ((s.sum(axis=1) - 0.5 * (s[:, 0] + s[:, -1])) / (len(s.T) - 1)).mean()  # Average AUC across targets
            aucs.append(auc)
        auc = float(np.mean(aucs))  # Average AUC across sequences

        return auc, scores_np

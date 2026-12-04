import unittest

import torch

from config import FlowMatchingModelConfig
from flow_matching import FlowMatching, load_flow_state_dict


def _small_config() -> FlowMatchingModelConfig:
    return FlowMatchingModelConfig(
        d_model=32,
        latent_channels=4,
        num_tokens=16,
        n_layer=2,
        n_head=4,
        position_embedding="1d",
        input_adapter="linear",
        output_adapter="linear",
        total_steps=4,
    )


def _batch(config: FlowMatchingModelConfig, size: int = 6):
    generator = torch.Generator().manual_seed(0)
    xt = torch.randn(size, config.num_tokens, config.latent_channels, generator=generator)
    time = torch.linspace(0.0, 1.0, size)[:, None]
    labels = torch.zeros(size, config.category_num)
    labels[torch.arange(size), torch.arange(size) % config.category_num] = 1.0
    return xt, time, labels


def _activate_conditioning(model: FlowMatching, seed: int = 0) -> None:
    """Break AdaLN-Zero's identity initialization so the condition matters.

    A freshly built model ignores ``condition`` entirely because every
    modulation projection starts at zero.  Small random modulation weights
    make conditional and null velocities distinguishable in unit tests.
    """
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for block in model.flow_matching:
            block.ada_ln_modulation[-1].weight.normal_(
                mean=0.0, std=0.02, generator=generator
            )
            block.ada_ln_modulation[-1].bias.normal_(
                mean=0.0, std=0.02, generator=generator
            )


class ClassifierFreeGuidanceTests(unittest.TestCase):
    def test_null_label_selects_a_distinct_condition(self) -> None:
        config = _small_config()
        model = FlowMatching(model_config=config, device="cpu").eval()
        _activate_conditioning(model)
        xt, time, labels = _batch(config)
        null_labels = torch.zeros_like(labels)

        with torch.inference_mode():
            conditional = model(xt, time, labels)
            unconditional = model(xt, time, null_labels)

        self.assertEqual(tuple(conditional.shape), tuple(xt.shape))
        self.assertFalse(
            torch.allclose(conditional, unconditional),
            "the null condition must not collapse onto a real class",
        )

    def test_guidance_scale_one_is_conditional(self) -> None:
        config = _small_config()
        model = FlowMatching(model_config=config, device="cpu").eval()
        xt, time, labels = _batch(config)

        with torch.inference_mode():
            plain = model(xt, time, labels)
            guided = model.forward_with_guidance(xt, time, labels, 1.0)

        torch.testing.assert_close(guided, plain)

    def test_guidance_scale_zero_is_unconditional(self) -> None:
        config = _small_config()
        model = FlowMatching(model_config=config, device="cpu").eval()
        xt, time, labels = _batch(config)

        with torch.inference_mode():
            unconditional = model(xt, time, torch.zeros_like(labels))
            guided = model.forward_with_guidance(xt, time, labels, 0.0)

        torch.testing.assert_close(guided, unconditional)

    def test_guidance_extrapolates_cond_minus_uncond(self) -> None:
        config = _small_config()
        model = FlowMatching(model_config=config, device="cpu").eval()
        xt, time, labels = _batch(config)
        scale = 2.5

        with torch.inference_mode():
            conditional = model(xt, time, labels)
            unconditional = model(xt, time, torch.zeros_like(labels))
            guided = model.forward_with_guidance(xt, time, labels, scale)

        torch.testing.assert_close(
            guided,
            unconditional + scale * (conditional - unconditional),
        )

    def test_rejects_mixed_label_rows(self) -> None:
        config = _small_config()
        model = FlowMatching(model_config=config, device="cpu").eval()
        xt, time, labels = _batch(config)
        broken = labels.clone()
        broken[0] = 0.5  # neither one-hot nor the all-zero null condition

        with self.assertRaises(ValueError):
            model(xt, time, broken)

    def test_null_embedding_starts_at_uniform_class_mixture(self) -> None:
        config = _small_config()
        model = FlowMatching(model_config=config, device="cpu")
        uniform = torch.full((1, config.category_num), 1.0 / config.category_num)
        expected = model.label_embed(uniform).squeeze(0)

        torch.testing.assert_close(model.null_label_embedding, expected)


class CfgCheckpointCompatibilityTests(unittest.TestCase):
    def _model_and_state(self) -> tuple[FlowMatching, dict]:
        config = _small_config()
        source = FlowMatching(model_config=config, device="cpu")
        state = {key: value.clone() for key, value in source.state_dict().items()}
        target = FlowMatching(model_config=config, device="cpu")
        return target, state

    def test_pre_cfg_checkpoint_loads_and_keeps_initialized_null_embedding(
        self,
    ) -> None:
        target, state = self._model_and_state()
        del state["null_label_embedding"]

        expected_null = target.null_label_embedding.detach().clone()
        load_flow_state_dict(target, state, source="unit-test")

        torch.testing.assert_close(
            target.null_label_embedding, expected_null
        )
        torch.testing.assert_close(
            target.label_embed.weight, state["label_embed.weight"]
        )

    def test_other_missing_parameters_still_raise(self) -> None:
        target, state = self._model_and_state()
        del state["null_label_embedding"]
        del state["label_embed.weight"]

        with self.assertRaises(RuntimeError):
            load_flow_state_dict(target, state, source="unit-test")

    def test_unexpected_parameters_still_raise(self) -> None:
        target, state = self._model_and_state()
        state["unexpected.weight"] = torch.zeros(1)

        with self.assertRaises(RuntimeError):
            load_flow_state_dict(target, state, source="unit-test")


class ConditionInjectionModeTests(unittest.TestCase):
    """token_inject keeps the condition while dropping AdaLN modulation."""

    def _config(self, conditioning: str) -> FlowMatchingModelConfig:
        return FlowMatchingModelConfig(
            d_model=32,
            latent_channels=4,
            num_tokens=16,
            n_layer=2,
            n_head=4,
            position_embedding="1d",
            input_adapter="linear",
            output_adapter="linear",
            total_steps=4,
            conditioning=conditioning,
        )

    def test_token_inject_builds_and_runs(self) -> None:
        config = self._config("token_inject")
        model = FlowMatching(model_config=config, device="cpu").eval()
        xt, time, labels = _batch(config)

        with torch.inference_mode():
            velocity = model(xt, time, labels)

        self.assertEqual(tuple(velocity.shape), tuple(xt.shape))
        self.assertTrue(torch.isfinite(velocity).all())

    def test_token_inject_has_no_ada_ln_modules(self) -> None:
        model = FlowMatching(
            model_config=self._config("token_inject"), device="cpu"
        ).eval()
        for block in model.flow_matching:
            self.assertFalse(
                hasattr(block, "ada_ln_modulation"),
                "token_inject blocks must not carry AdaLN modulation",
            )

    def test_token_inject_still_supports_classifier_free_guidance(self) -> None:
        """The condition must remain live, or CFG would be a no-op."""
        config = self._config("token_inject")
        model = FlowMatching(model_config=config, device="cpu").eval()
        xt, time, labels = _batch(config)
        null_labels = torch.zeros_like(labels)

        with torch.inference_mode():
            conditional = model(xt, time, labels)
            unconditional = model(xt, time, null_labels)

        # Unlike AdaLN-Zero (which starts at identity), token injection feeds
        # the condition straight in, so it is live before any training.
        self.assertFalse(
            torch.allclose(conditional, unconditional),
            "token_inject must keep conditional and null fields distinct",
        )

    def test_unknown_conditioning_mode_is_rejected(self) -> None:
        with self.assertRaises(RuntimeError):
            FlowMatching(model_config=self._config("bogus"), device="cpu")


if __name__ == "__main__":
    unittest.main()

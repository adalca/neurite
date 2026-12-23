"""Check the hidden activations selected by each public constructor."""

import pytest
import torch

import neurite as ne


def test_sampling_blocks_and_factories_default_to_leaky_relu():
    """Standalone blocks and factory-built blocks use the same negative slope."""
    down, _ = ne.utils.downsampling_conv_blocks(ndim=2, nb_features=[1, 2])
    up, _ = ne.utils.upsampling_conv_blocks(ndim=2, nb_features=[2])
    blocks = [
        ne.nn.modules.DownsampleConvBlock(2, 1, 2),
        ne.nn.modules.UpsampleConvBlock(2, 2, 2),
        down[0],
        up[0],
    ]
    for block in blocks:
        activation = block.conv_block.activation0.activation
        assert isinstance(activation, torch.nn.LeakyReLU)
        assert activation.negative_slope == 0.01


@pytest.mark.parametrize("model_type, options", [
    (ne.nn.models.BasicUNet, {}),
    (ne.nn.models.BasicAutoencoder, {"latent_features": 2}),
])
def test_model_activation_defaults(model_type, options):
    """Each hidden convolution uses LeakyReLU and the output stays linear."""
    model = model_type(ndim=2, in_channels=1, out_channels=1, nb_features=[2], **options)
    hidden = [layer.activation for name, layer in model.named_modules()
              if isinstance(layer, ne.nn.modules.Activation) and not name.startswith("out_layer.")]
    assert hidden
    for activation in hidden:
        assert isinstance(activation, torch.nn.LeakyReLU)
        assert activation.negative_slope == 0.01
    assert isinstance(model.out_layer.activation0.activation, torch.nn.Identity)

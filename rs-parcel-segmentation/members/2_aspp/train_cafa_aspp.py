#!/usr/bin/env python3
"""Run the baseline with only its standard ASPP replaced by CAFA-ASPP."""

import segmentation_models_pytorch as smp

import train as baseline
from cafa_aspp import CAFAASPP


_baseline_get_args = baseline.get_args


def get_args():
    args = _baseline_get_args()
    args.arch = "deeplabv3plus_cafa_aspp"
    args.aspp = "cafa-aspp"
    args.cafa_reference = "shared_stem_feature"
    return args


def build_model(args):
    """Same DeepLabV3+/ResNet50 baseline, replacing only decoder ASPP[0]."""
    model = smp.DeepLabV3Plus(
        encoder_name="resnet50",
        encoder_weights=getattr(args, "encoder_weights", "imagenet"),
        encoder_output_stride=16,
        decoder_atrous_rates=(6, 12, 18),
        classes=args.num_classes,
    )
    in_channels = model.encoder.out_channels[-1]
    model.decoder.aspp[0] = CAFAASPP(
        in_channels=in_channels,
        out_channels=256,
        atrous_rates=(6, 12, 18),
        dropout=0.5,
    )
    return model


if __name__ == "__main__":
    # Reuse the original training/evaluation pipeline verbatim.
    baseline.get_args = get_args
    baseline.build_model = build_model
    baseline.main()


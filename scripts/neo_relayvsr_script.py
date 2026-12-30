# SPDX-FileCopyrightText: 2026 AMGarkin
# SPDX-License-Identifier: AGPL-3.0-only

"""Register RelayVSR for image generation and Extras image and video processing."""

from neo_imagesr.extras import RelayVSRExtras
from neo_imagesr.panels import RelayVSR

__all__ = ["RelayVSR", "RelayVSRExtras"]

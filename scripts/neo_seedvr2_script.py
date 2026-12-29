# SPDX-FileCopyrightText: 2026 AMGarkin
# SPDX-License-Identifier: AGPL-3.0-only

"""Register the SeedVR2 panel independently of Kandinsky ImageSR."""

from neo_imagesr.extras import SeedVR2Extras
from neo_imagesr.panels import SeedVR2

__all__ = ["SeedVR2", "SeedVR2Extras"]

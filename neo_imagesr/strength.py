# SPDX-FileCopyrightText: 2026 kandinskylab
# SPDX-FileCopyrightText: 2026 gen-ai-team
# SPDX-License-Identifier: MIT

"""Map ImageSR scale and creativity to Kandinsky Lab's calibrated timesteps."""

# See licenses/KandinskyImageSR/LICENSE-MIT
CREATIVITY_TIMESTEPS = {
    1: (0.005, 0.015, 0.025, 0.035, 0.05, 0.07, 0.086, 0.10, 0.118),
    2: (0.07, 0.086, 0.118, 0.134, 0.15, 0.18, 0.21, 0.27, 0.30),
    4: (0.17, 0.1885, 0.207, 0.2255, 0.244, 0.278, 0.312, 0.346, 0.38),
}

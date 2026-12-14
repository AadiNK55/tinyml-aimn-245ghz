#include <stdint.h>
uint8_t tinyml_predict_state_float(uint16_t a1, uint16_t a2, uint16_t a3) {
    float f1 = (float)a1, f2 = (float)a2, f3 = (float)a3, g[4];
    g[0] = (f2 - f1) / (f1 + f2 + 1.0f); g[1] = (f3 - f2) / (f2 + f3 + 1.0f);
    g[2] = (f3 - f1) / (f1 + f3 + 1.0f); float gm = (f1 > f2) ? f1 : f2; g[3] = (f3 > gm) ? f3 : gm;
    if (g[0] <= 0.0209902f) {
        if (g[0] <= -0.0784767f) {
            if (g[0] <= -0.1834514f) {
                if (g[1] <= -0.5335017f) {
                    if (g[0] <= -0.3208428f) {
                        return 1U;
                    } else {
                        return 2U;
                    }
                } else {
                    if (g[0] <= -0.2402749f) {
                        return 0U;
                    } else {
                        return 1U;
                    }
                }
            } else {
                if (g[1] <= -0.5267132f) {
                    if (g[0] <= -0.1266974f) {
                        return 2U;
                    } else {
                        return 3U;
                    }
                } else {
                    if (g[0] <= -0.1298649f) {
                        return 1U;
                    } else {
                        return 2U;
                    }
                }
            }
        } else {
            if (g[0] <= -0.0263592f) {
                if (g[1] <= -0.4289223f) {
                    if (g[3] <= 15.5000000f) {
                        return 2U;
                    } else {
                        return 3U;
                    }
                } else {
                    if (g[0] <= -0.0530019f) {
                        return 2U;
                    } else {
                        return 3U;
                    }
                }
            } else {
                if (g[0] <= 0.0002260f) {
                    if (g[2] <= -0.2627877f) {
                        return 3U;
                    } else {
                        return 4U;
                    }
                } else {
                    if (g[3] <= 164.0000000f) {
                        return 4U;
                    } else {
                        return 4U;
                    }
                }
            }
        }
    } else {
        if (g[2] <= -0.1278523f) {
            if (g[0] <= 0.1008232f) {
                if (g[2] <= -0.2476222f) {
                    if (g[0] <= 0.0552239f) {
                        return 4U;
                    } else {
                        return 5U;
                    }
                } else {
                    if (g[0] <= 0.0615135f) {
                        return 5U;
                    } else {
                        return 6U;
                    }
                }
            } else {
                if (g[2] <= -0.2637797f) {
                    if (g[0] <= 0.1582474f) {
                        return 5U;
                    } else {
                        return 6U;
                    }
                } else {
                    if (g[0] <= 0.1510531f) {
                        return 6U;
                    } else {
                        return 7U;
                    }
                }
            }
        } else {
            if (g[2] <= 0.0078663f) {
                if (g[0] <= 0.0964287f) {
                    if (g[2] <= -0.0500580f) {
                        return 7U;
                    } else {
                        return 8U;
                    }
                } else {
                    if (g[2] <= -0.0566987f) {
                        return 8U;
                    } else {
                        return 8U;
                    }
                }
            } else {
                if (g[1] <= -0.0254948f) {
                    if (g[2] <= 0.0668362f) {
                        return 9U;
                    } else {
                        return 10U;
                    }
                } else {
                    if (g[1] <= 0.0502036f) {
                        return 11U;
                    } else {
                        return 12U;
                    }
                }
            }
        }
    }
}

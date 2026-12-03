/* Naive IEEE-754 Float TinyML AIMN (uses software division on Cortex-M0+) */
#include <stdint.h>

uint8_t tinyml_predict_state_float(uint16_t a1, uint16_t a2, uint16_t a3) {
    float f1 = (float)a1, f2 = (float)a2, f3 = (float)a3;
    float g[4];
    g[0] = (f2 - f1) / (f1 + f2 + 1.0f);
    g[1] = (f3 - f2) / (f2 + f3 + 1.0f);
    g[2] = (f3 - f1) / (f1 + f3 + 1.0f);
    float gm = (f1 > f2) ? f1 : f2;
    g[3] = (f3 > gm) ? f3 : gm;
    if (g[0] <= 0.0104137f) {
        if (g[0] <= -0.1024766f) {
            if (g[1] <= -0.5134960f) {
                if (g[0] <= -0.2192467f) {
                    if (g[0] <= -0.3540381f) {
                        return 1U;
                    } else {
                        return 1U;
                    }
                } else {
                    if (g[1] <= -0.6125054f) {
                        return 3U;
                    } else {
                        return 2U;
                    }
                }
            } else {
                if (g[0] <= -0.1699609f) {
                    if (g[0] <= -0.2270384f) {
                        return 0U;
                    } else {
                        return 1U;
                    }
                } else {
                    if (g[1] <= -0.4245858f) {
                        return 2U;
                    } else {
                        return 1U;
                    }
                }
            }
        } else {
            if (g[0] <= -0.0338268f) {
                if (g[1] <= -0.4223524f) {
                    if (g[0] <= -0.0803071f) {
                        return 2U;
                    } else {
                        return 3U;
                    }
                } else {
                    if (g[0] <= -0.0647581f) {
                        return 2U;
                    } else {
                        return 2U;
                    }
                }
            } else {
                if (g[0] <= -0.0101462f) {
                    if (g[1] <= -0.5601134f) {
                        return 4U;
                    } else {
                        return 3U;
                    }
                } else {
                    if (g[3] <= 35.5000000f) {
                        return 3U;
                    } else {
                        return 4U;
                    }
                }
            }
        }
    } else {
        if (g[2] <= -0.1448216f) {
            if (g[0] <= 0.1026655f) {
                if (g[2] <= -0.2473288f) {
                    if (g[0] <= 0.0467088f) {
                        return 4U;
                    } else {
                        return 5U;
                    }
                } else {
                    if (g[0] <= 0.0434212f) {
                        return 5U;
                    } else {
                        return 6U;
                    }
                }
            } else {
                if (g[2] <= -0.3004572f) {
                    if (g[2] <= -0.4486212f) {
                        return 5U;
                    } else {
                        return 6U;
                    }
                } else {
                    if (g[0] <= 0.1792301f) {
                        return 6U;
                    } else {
                        return 7U;
                    }
                }
            }
        } else {
            if (g[2] <= 0.0033200f) {
                if (g[2] <= -0.0833373f) {
                    if (g[0] <= 0.1503555f) {
                        return 7U;
                    } else {
                        return 8U;
                    }
                } else {
                    if (g[0] <= 0.1102541f) {
                        return 8U;
                    } else {
                        return 8U;
                    }
                }
            } else {
                if (g[1] <= -0.0421800f) {
                    if (g[2] <= 0.0860445f) {
                        return 9U;
                    } else {
                        return 10U;
                    }
                } else {
                    if (g[1] <= 0.0425418f) {
                        return 11U;
                    } else {
                        return 12U;
                    }
                }
            }
        }
    }
}

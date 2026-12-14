/* ISO C99 UB-Free Division-Free Q15 TinyML AIMN (ARM Cortex-M0+) */
#include <stdint.h>
uint8_t tinyml_predict_state_q15(uint16_t a1, uint16_t a2, uint16_t a3) {
    int32_t d1 = ((int32_t)a2 - (int32_t)a1) * 32768, s1 = (int32_t)a1 + (int32_t)a2 + 1;
    int32_t d2 = ((int32_t)a3 - (int32_t)a2) * 32768, s2 = (int32_t)a2 + (int32_t)a3 + 1;
    int32_t d3 = ((int32_t)a3 - (int32_t)a1) * 32768, s3 = (int32_t)a1 + (int32_t)a3 + 1;
    uint16_t amax = (a1 > a2) ? a1 : a2; if (a3 > amax) amax = a3;
    if (d1 <= (688) * s1) {
        if (d1 <= (-2572) * s1) {
            if (d1 <= (-6011) * s1) {
                if (d2 <= (-17482) * s2) {
                    if (d1 <= (-10513) * s1) {
                        return 1U;
                    } else {
                        return 2U;
                    }
                } else {
                    if (d1 <= (-7873) * s1) {
                        return 0U;
                    } else {
                        return 1U;
                    }
                }
            } else {
                if (d2 <= (-17259) * s2) {
                    if (d1 <= (-4152) * s1) {
                        return 2U;
                    } else {
                        return 3U;
                    }
                } else {
                    if (d1 <= (-4255) * s1) {
                        return 1U;
                    } else {
                        return 2U;
                    }
                }
            }
        } else {
            if (d1 <= (-864) * s1) {
                if (d2 <= (-14055) * s2) {
                    if ((int32_t)amax <= 15) {
                        return 2U;
                    } else {
                        return 3U;
                    }
                } else {
                    if (d1 <= (-1737) * s1) {
                        return 2U;
                    } else {
                        return 3U;
                    }
                }
            } else {
                if (d1 <= (7) * s1) {
                    if (d3 <= (-8611) * s3) {
                        return 3U;
                    } else {
                        return 4U;
                    }
                } else {
                    if ((int32_t)amax <= 164) {
                        return 4U;
                    } else {
                        return 4U;
                    }
                }
            }
        }
    } else {
        if (d3 <= (-4189) * s3) {
            if (d1 <= (3304) * s1) {
                if (d3 <= (-8114) * s3) {
                    if (d1 <= (1810) * s1) {
                        return 4U;
                    } else {
                        return 5U;
                    }
                } else {
                    if (d1 <= (2016) * s1) {
                        return 5U;
                    } else {
                        return 6U;
                    }
                }
            } else {
                if (d3 <= (-8644) * s3) {
                    if (d1 <= (5185) * s1) {
                        return 5U;
                    } else {
                        return 6U;
                    }
                } else {
                    if (d1 <= (4950) * s1) {
                        return 6U;
                    } else {
                        return 7U;
                    }
                }
            }
        } else {
            if (d3 <= (258) * s3) {
                if (d1 <= (3160) * s1) {
                    if (d3 <= (-1640) * s3) {
                        return 7U;
                    } else {
                        return 8U;
                    }
                } else {
                    if (d3 <= (-1858) * s3) {
                        return 8U;
                    } else {
                        return 8U;
                    }
                }
            } else {
                if (d2 <= (-835) * s2) {
                    if (d3 <= (2190) * s3) {
                        return 9U;
                    } else {
                        return 10U;
                    }
                } else {
                    if (d2 <= (1645) * s2) {
                        return 11U;
                    } else {
                        return 12U;
                    }
                }
            }
        }
    }
}

/* Auto-generated Division-Free Q15 Fixed-Point TinyML AIMN (ARM Cortex-M0+) */
#include <stdint.h>

uint8_t tinyml_predict_state_q15(uint16_t a1, uint16_t a2, uint16_t a3) {
    int32_t d1 = ((int32_t)a2 - (int32_t)a1) << 15;
    int32_t s1 = (int32_t)a1 + (int32_t)a2 + 1;
    int32_t d2 = ((int32_t)a3 - (int32_t)a2) << 15;
    int32_t s2 = (int32_t)a2 + (int32_t)a3 + 1;
    int32_t d3 = ((int32_t)a3 - (int32_t)a1) << 15;
    int32_t s3 = (int32_t)a1 + (int32_t)a3 + 1;
    uint16_t amax = (a1 > a2) ? a1 : a2;
    if (a3 > amax) amax = a3;
    if (d1 <= (341) * s1) {
        if (d1 <= (-3358) * s1) {
            if (d2 <= (-16827) * s2) {
                if (d1 <= (-7185) * s1) {
                    if (d1 <= (-11602) * s1) {
                        return 1U;
                    } else {
                        return 1U;
                    }
                } else {
                    if (d2 <= (-20071) * s2) {
                        return 3U;
                    } else {
                        return 2U;
                    }
                }
            } else {
                if (d1 <= (-5570) * s1) {
                    if (d1 <= (-7440) * s1) {
                        return 0U;
                    } else {
                        return 1U;
                    }
                } else {
                    if (d2 <= (-13913) * s2) {
                        return 2U;
                    } else {
                        return 1U;
                    }
                }
            }
        } else {
            if (d1 <= (-1109) * s1) {
                if (d2 <= (-13840) * s2) {
                    if (d1 <= (-2632) * s1) {
                        return 2U;
                    } else {
                        return 3U;
                    }
                } else {
                    if (d1 <= (-2122) * s1) {
                        return 2U;
                    } else {
                        return 2U;
                    }
                }
            } else {
                if (d1 <= (-333) * s1) {
                    if (d2 <= (-18354) * s2) {
                        return 4U;
                    } else {
                        return 3U;
                    }
                } else {
                    if ((int32_t)amax <= 35) {
                        return 3U;
                    } else {
                        return 4U;
                    }
                }
            }
        }
    } else {
        if (d3 <= (-4746) * s3) {
            if (d1 <= (3364) * s1) {
                if (d3 <= (-8105) * s3) {
                    if (d1 <= (1530) * s1) {
                        return 4U;
                    } else {
                        return 5U;
                    }
                } else {
                    if (d1 <= (1422) * s1) {
                        return 5U;
                    } else {
                        return 6U;
                    }
                }
            } else {
                if (d3 <= (-9846) * s3) {
                    if (d3 <= (-14701) * s3) {
                        return 5U;
                    } else {
                        return 6U;
                    }
                } else {
                    if (d1 <= (5873) * s1) {
                        return 6U;
                    } else {
                        return 7U;
                    }
                }
            }
        } else {
            if (d3 <= (108) * s3) {
                if (d3 <= (-2731) * s3) {
                    if (d1 <= (4926) * s1) {
                        return 7U;
                    } else {
                        return 8U;
                    }
                } else {
                    if (d1 <= (3612) * s1) {
                        return 8U;
                    } else {
                        return 8U;
                    }
                }
            } else {
                if (d2 <= (-1383) * s2) {
                    if (d3 <= (2819) * s3) {
                        return 9U;
                    } else {
                        return 10U;
                    }
                } else {
                    if (d2 <= (1394) * s2) {
                        return 11U;
                    } else {
                        return 12U;
                    }
                }
            }
        }
    }
}

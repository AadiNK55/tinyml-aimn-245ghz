#include <stdint.h>
uint8_t tinyml_predict_state_float(uint16_t a1, uint16_t a2, uint16_t a3);
volatile uint16_t g_a1=100, g_a2=250, g_a3=180;
volatile uint8_t g_out;
void _start(void) { g_out = tinyml_predict_state_float(g_a1, g_a2, g_a3); while(1){} }

#include <stdint.h>
uint8_t tinyml_predict_state_float(uint16_t,uint16_t,uint16_t);
volatile uint16_t ga=100,gb=250,gc=180; volatile uint8_t go;
void _start(void){go=tinyml_predict_state_float(ga,gb,gc); while(1){}}

#include <stdint.h>
uint8_t tinyml_predict_state_q15(uint16_t,uint16_t,uint16_t);
volatile uint16_t ga=100,gb=250,gc=180; volatile uint8_t go;
void _start(void){go=tinyml_predict_state_q15(ga,gb,gc); while(1){}}

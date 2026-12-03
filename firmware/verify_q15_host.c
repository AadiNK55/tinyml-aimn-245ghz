
#include <stdio.h>
#include <stdint.h>
uint8_t tinyml_predict_state_q15(uint16_t a1, uint16_t a2, uint16_t a3);
int main(void) {
    unsigned int a1, a2, a3;
    while (scanf("%u %u %u", &a1, &a2, &a3) == 3) {
        printf("%u\n", (unsigned int)tinyml_predict_state_q15((uint16_t)a1, (uint16_t)a2, (uint16_t)a3));
    }
    return 0;
}

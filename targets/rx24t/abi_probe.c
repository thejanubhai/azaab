/* RX ABI inspection probe. Compile with the exact target toolchain and inspect
 * the generated assembly; this is not a board test or startup routine.
 */
#include <stdint.h>

__attribute__((noinline))
int32_t azaab_rx24t_abi_probe(int32_t a, int32_t b, int32_t c, int32_t d)
{
    volatile int32_t sum = a + b + c + d;
    return sum;
}

#include <stdio.h>
#include <time.h>
/* CLOCK_MONOTONIC matches the OpenCL timeline; /proc/uptime includes suspend. */
int main(void) {
    struct timespec mono, real;
    if (clock_gettime(CLOCK_MONOTONIC, &mono) || clock_gettime(CLOCK_REALTIME, &real)) return 1;
    printf("%lld %lld\n", (long long)mono.tv_sec * 1000000 + mono.tv_nsec / 1000,
           (long long)real.tv_sec * 1000 + real.tv_nsec / 1000000);
    return 0;
}

unsigned long long combine(
    int a0,
    unsigned char a1,
    short a2,
    unsigned int a3,
    long a4,
    unsigned long long a5,
    int a6,
    unsigned short a7,
    signed char a8,
    unsigned int a9
) {
    return a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7 + a8 + a9;
}

int main(void) {
    unsigned long long value = combine(1, 250, -30, 4000U, 50000L, 600000ULL, 7, 800U, -9, 10000U);
    return value == 665019ULL;
}

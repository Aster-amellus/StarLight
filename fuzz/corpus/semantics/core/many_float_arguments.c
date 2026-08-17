float combine(
    float a0,
    float a1,
    float a2,
    float a3,
    float a4,
    float a5,
    float a6,
    float a7,
    float a8,
    float a9
) {
    return a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7 + a8 + a9;
}

int main(void) {
    float sum = combine(1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0);
    return sum == 55.0;
}

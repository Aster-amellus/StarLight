int main(void) {
    unsigned int value = 4294967290U;
    value = value + 19U;
    value = value * 3U;
    value = value - 7U;
    if (value != 32U) {
        return 1;
    }
    return value >> 2;
}

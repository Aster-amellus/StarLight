int main(void) {
    int negative = -1;
    unsigned int one = 1U;
    unsigned int high = 0x80000000U;
    int result = 0;
    if (negative > one) {
        result = result + 1;
    }
    if (negative > high) {
        result = result + 2;
    }
    if ((negative + one) == 0U) {
        result = result + 4;
    }
    return result;
}

int main(void) {
    unsigned char large = 250;
    signed char negative = -7;
    unsigned short half = 60000U;
    int promoted = large + negative;
    int shifted = (half >> 4) + (large << 3);
    if (promoted != 243) {
        return 1;
    }
    return shifted - 5750;
}

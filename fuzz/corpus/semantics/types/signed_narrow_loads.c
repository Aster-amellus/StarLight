signed char signed_bytes[4] = {-128, -7, 0, 127};
short signed_halves[4] = {-32768, -1234, 1234, 32767};

int main(void) {
    int total = signed_bytes[0] + signed_bytes[1] + signed_bytes[3];
    total = total + signed_halves[0] / 256 + signed_halves[1] / 2;
    total = total + signed_halves[2] / 2 + signed_halves[3] / 256;
    return total;
}

unsigned char bytes[6] = {7, 19, 31, 43, 55, 67};
unsigned short halves[4] = {0x1234U, 0x4567U, 0x89abU, 0xcdefU};
unsigned long long words[3] = {
    0x1122334455667788ULL,
    0x0102030405060708ULL,
    0xfedcba9876543210ULL,
};

int main(void) {
    if (bytes[1] != 19U || bytes[5] != 67U) {
        return 1;
    }
    if (halves[1] != 0x4567U || halves[3] != 0xcdefU) {
        return 2;
    }
    if (words[1] != 0x0102030405060708ULL) {
        return 3;
    }
    return 0;
}

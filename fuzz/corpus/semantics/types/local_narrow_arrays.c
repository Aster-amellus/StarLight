int main(void) {
    unsigned int before = 0x13572468U;
    unsigned char bytes[6] = {11, 22};
    unsigned short halves[4] = {0x1234U};
    unsigned long long words[3] = {0x1122334455667788ULL};
    unsigned int after = 0x24681357U;
    bytes[5] = 37;
    halves[3] = 0xabcdU;
    words[2] = words[0] + halves[3] + bytes[5];
    if (before != 0x13572468U || after != 0x24681357U) {
        return 1;
    }
    if (bytes[2] != 0U || halves[2] != 0U || words[1] != 0ULL) {
        return 2;
    }
    return words[2] == 0x112233445567237aULL;
}

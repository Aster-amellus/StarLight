unsigned long long rotate_parts(unsigned long long value) {
    return (value << 13) | (value >> 51);
}

int main(void) {
    unsigned long long value = 0x0123456789abcdefULL;
    unsigned long long rotated = rotate_parts(value);
    unsigned long long mixed = rotated ^ 0xfedcba9876543210ULL;
    if (rotated != 0x68acf13579bde024ULL) {
        return 1;
    }
    return mixed == 0x96704bad0fe9d234ULL;
}

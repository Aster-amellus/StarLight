int input[33] = {
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11,
    12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22,
    23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33,
};
int output[33];

int main(void) {
    int i = 0;
    while (i < 33) {
        output[i] = input[i] + 9;
        i = i + 2;
    }

    int checksum = 0;
    i = 0;
    while (i < 33) {
        checksum = checksum + output[i] * (i + 1);
        i = i + 1;
    }
    return checksum;
}

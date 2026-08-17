int input[37] = {
    3,  5,  8,  13, 21, 34, 55,  1,  2,  4,  7,  11, 16,
    22, 29, 37, 46, 56, 67, 79, 92, 106, 9,  18, 27, 36,
    45, 54, 63, 72, 81, 90, 99, 108, 117, 126, 135,
};
int output[37];

int main(void) {
    int i = 0;
    while (i < 37) {
        output[i] = input[i] + 7;
        i = i + 1;
    }

    int checksum = 0;
    i = 0;
    while (i < 37) {
        checksum = checksum + output[i] * (i + 1);
        i = i + 1;
    }
    return checksum;
}

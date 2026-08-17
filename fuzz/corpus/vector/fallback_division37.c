int input[37] = {
    9,  15, 21, 27, 33, 39, 45, 51, 57, 63, 69, 75, 81,
    87, 93, 99, 105, 111, 117, 123, 129, 135, 141, 147, 153,
    159, 165, 171, 177, 183, 189, 195, 201, 207, 213, 219, 225,
};
int output[37];

int main(void) {
    int i = 0;
    while (i < 37) {
        output[i] = input[i] / 3;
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

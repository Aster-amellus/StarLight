int left[17] = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59};
int right[17] = {61, 57, 53, 49, 45, 41, 37, 33, 29, 25, 21, 17, 13, 9, 7, 5, 3};
int output[17];

int main(void) {
    int i = 0;
    while (i < 17) {
        output[i] = left[i] * right[i] - 3;
        i = i + 1;
    }

    int checksum = 0;
    i = 0;
    while (i < 17) {
        checksum = checksum ^ (output[i] + i * 97);
        i = i + 1;
    }
    return checksum;
}

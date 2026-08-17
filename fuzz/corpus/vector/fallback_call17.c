int input[17] = {1, 4, 9, 16, 25, 36, 49, 64, 81, 100, 121, 144, 169, 196, 225, 256, 289};
int output[17];

int odd_step(int value);

int even_step(int value) {
    if (value == 0) {
        return 0;
    }
    return odd_step(value - 1) + 1;
}

int odd_step(int value) {
    if (value == 0) {
        return 0;
    }
    return even_step(value - 1) + 1;
}

int main(void) {
    int i = 0;
    while (i < 17) {
        output[i] = odd_step(i + 1) + input[i];
        i = i + 1;
    }

    int checksum = 0;
    i = 0;
    while (i < 17) {
        checksum = checksum ^ (output[i] + i * 31);
        i = i + 1;
    }
    return checksum;
}

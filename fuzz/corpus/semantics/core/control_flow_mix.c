int main(void) {
    int total = 0;
    int i;
    for (i = 0; i < 13; i = i + 1) {
        switch (i & 3) {
            case 0:
                total = total + i * 3;
                break;
            case 1:
                total = total - i;
                break;
            case 2:
                total = total ^ (i + 17);
                break;
            default:
                total = total + 5;
                break;
        }
    }
    do {
        total = total + i;
        i = i - 2;
    } while (i > 0);
    return total;
}

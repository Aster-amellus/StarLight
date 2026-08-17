int main(void) {
    int i = 0;
    int total = 0;
    while (i < 30) {
        i = i + 1;
        if ((i % 3) == 0) {
            continue;
        }
        if (i > 19) {
            break;
        }
        total = total + i;
    }
    return total * 10 + i;
}

int main() {
    int i = 0;
    int total = 0;
    do {
        switch (i & 3) {
            case 0:
                total += i << 1;
                break;
            case 1:
                total ^= i + 7;
                break;
            case 2:
                total += (i ? 3 : 5);
                break;
            default:
                total -= ~i;
                break;
        }
        i++;
    } while (i < 6);
    return total;
}

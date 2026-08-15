int main() {
    int total = 0;
    for (int i = 0; i < 16; i++) {
        if ((i & 1) == 0) {
            total += i * 3;
        } else {
            total -= i;
        }
    }
    return total;
}

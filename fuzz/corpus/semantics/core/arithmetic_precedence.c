int mix(int a, int b, int c) {
    return a + b * c - (a - b) * (c + 2);
}

int main(void) {
    int first = mix(7, 5, 3);
    int second = mix(-4, 9, 2);
    return first * 17 + second;
}

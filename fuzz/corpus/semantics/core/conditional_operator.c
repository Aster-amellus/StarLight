int choose(int condition, int left, int right) {
    return condition ? left : right;
}

int main(void) {
    int a = choose(0, 17, 29);
    int b = choose(-3, 41, 53);
    int c = a > b ? a - b : b - a;
    return a * 100 + b * 10 + c;
}
